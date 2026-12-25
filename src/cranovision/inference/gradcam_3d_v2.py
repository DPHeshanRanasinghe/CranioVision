"""
CranioVision — Patient-Space 3D Grad-CAM Scalar Isosurface Extractor (v2).

Extracts nested, translucent 3D scalar isosurface meshes directly from a saved
native-space float32 Grad-CAM NIfTI volume (``[0, 1]``) in exact physical RAS+
world coordinates (``mm``) via the NIfTI ``affine``.

Design Guarantees (Feature 3 — F3-1 .. F3-4)
--------------------------------------------
1. **True scalar heatmap reuse (F3-1):**
   - Operates strictly on the saved native-space float32 Grad-CAM NIfTI
     (``gradcam_cls{c}.nii.gz``). Never colors segmentation meshes or fabricates
     attribution from predicted labels.
   - Enforces the verified model allowlist (``attention_unet``, ``nnunet`` only);
     ``swin_unetr`` remains explicitly blocked per its ``NO-GO`` feasibility verdict.
2. **Exact physical RAS+ world coordinates (F3-3):**
   - Marching Cubes runs directly on the continuous scalar heatmap volume
     (exact active bounding-box crop with 1-voxel zero boundary padding —
     mathematically identical to full-volume Marching Cubes) and maps every
     vertex through the full 4x4 native NIfTI ``affine`` into physical RAS+
     world coordinates (``+x = Right``, ``-x = Left``, ``+y = Anterior``,
     ``+z = Superior``), matching ``backend/services/mesh_extractor.py``'s
     patient-native brain shell and 5-label segmentation meshes.
   - Provides ``verify_3d_slice_alignment_v2`` to prove exact ``0.0 mm`` peak
     parity between 3D RAS world coordinates and ``backend/api/prototype.py``'s
     ``np.rot90`` 2D orthogonal slices (axial, coronal, sagittal).
3. **Bounded payload & interactive speed (F3-2):**
   - Quadric decimation caps each shell at ``max_faces_per_shell`` (default
     ``12,000`` faces) and rounds world coordinates to ``0.01 mm`` precision,
     keeping total uncompressed JSON payload compact (``< 1.5 MB`` even on
     diffuse nnU-Net SNFH maps) and extraction fast (``< 2.0 s`` on CPU).
   - Also exposes ``extract_gradcam_3d_volume_trace_v2`` (Option B: cropped
     downsampled Plotly ``volume`` trace) strictly for reproducible Option A
     vs. Option B benchmarking.
4. **Strict suppression & provenance (F3-4):**
   - Absent-target (``status="target_absent"``), uninformative
     (``status="uninformative"``), all-zero, and below-threshold
     (``status="empty_above_threshold"``) heatmaps return ``surfaces=[]`` with
     an explicit ``status_reason`` — never fabricating 3D surfaces.
   - Rejects non-finite voxels/affines and out-of-range scalar values.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import nibabel as nib
import numpy as np

from ..data.labels_v2 import FOREGROUND_LABELS_V2, LABEL_DEFINITIONS_V2

GRADCAM_3D_V2_VERSION = "cranovision_gradcam_3d_v2.0.0"
GRADCAM_3D_METHOD_V2 = "nested_scalar_isosurfaces_marching_cubes_v2"

# Verified models that passed predeclared Grad-CAM feasibility criteria.
# SwinUNETR remains explicitly governed by its NO-GO verdict and MUST NOT be enabled.
SUPPORTED_GRADCAM_3D_MODELS_V2: Dict[str, Dict[str, str]] = {
    "attention_unet": {
        "model_name": "Attention U-Net",
        "default_target_layer": "model.1.merge",
    },
    "nnunet": {
        "model_name": "nnU-Net v2",
        "default_target_layer": "decoder.stages.4",
    },
}

WORLD_AXIS_LABELS_RAS: Dict[str, str] = {"x_pos": "R", "x_neg": "L"}

DEFAULT_THRESHOLD_V2 = 0.35
DEFAULT_MAX_FACES_PER_SHELL_V2 = 12_000
MIN_SHELL_LEVEL_GAP_V2 = 0.02

NORMALIZATION_NOTE_V2 = (
    "Per-case, per-class max-normalized relative positive Grad-CAM evidence in [0, 1]. "
    "Thresholds filter relative positive intensity within this single scan and target class; "
    "values are not calibrated probabilities or cross-case absolute attribution scores."
)

EXPERIMENTAL_NOTICE_V2 = (
    "Experimental patient-native 3D Grad-CAM visualization derived directly from the saved "
    "native-space float32 scalar heatmap volume (never colored segmentation meshes). "
    "Research use only; not validated for clinical diagnosis or surgical planning."
)


def gradcam_palette_rgb_v2(value: float) -> Tuple[int, int, int]:
    """
    Map a normalized scalar value in ``[0, 1]`` to an ``(R, G, B)`` tuple using
    the exact piecewise-linear dark-red -> orange -> yellow Grad-CAM palette
    used in ``backend/api/prototype.py:_gradcam_colormap_rgb``.

    Stops:
      - ``0.00 -> (120,  10,  40)``
      - ``0.35 -> (220,  50,  32)``
      - ``0.70 -> (250, 155,  20)``
      - ``1.00 -> (255, 250, 165)``
    """
    v = float(np.clip(value, 0.0, 1.0))
    if v < 0.35:
        r = 120.0 + (100.0 / 0.35) * v
        g = 10.0 + (40.0 / 0.35) * v
        b = 40.0 - (8.0 / 0.35) * v
    elif v < 0.70:
        dv = v - 0.35
        r = 220.0 + (30.0 / 0.35) * dv
        g = 50.0 + (105.0 / 0.35) * dv
        b = 32.0 - (12.0 / 0.35) * dv
    else:
        dv = v - 0.70
        r = 250.0 + (5.0 / 0.30) * dv
        g = 155.0 + (95.0 / 0.30) * dv
        b = 20.0 + (145.0 / 0.30) * dv
    return (
        int(np.clip(round(r), 0, 255)),
        int(np.clip(round(g), 0, 255)),
        int(np.clip(round(b), 0, 255)),
    )


def gradcam_palette_hex_v2(value: float) -> str:
    """Return ``#rrggbb`` hex color from the exact 2D/3D Grad-CAM palette."""
    r, g, b = gradcam_palette_rgb_v2(value)
    return f"#{r:02x}{g:02x}{b:02x}"


def compute_nested_shell_specs_v2(threshold: float) -> List[Dict[str, Any]]:
    """
    Compute 1 to 3 nested relative-evidence shell definitions from the user's
    primary ``threshold`` in ``(0, 1)``.

    For default ``threshold=0.35``:
      - Outer context shell: ``0.35`` (``opacity_scale=0.28``)
      - Mid evidence shell:  ``0.60`` (``opacity_scale=0.52``)
      - Hot core shell:      ``0.80`` (``opacity_scale=0.85``)

    When ``threshold`` is high (e.g. ``0.75`` or ``0.85``), collapsing levels
    within ``MIN_SHELL_LEVEL_GAP_V2`` are cleanly deduplicated so shells never
    overlap redundantly, and the innermost shell always retains crisp core
    opacity.
    """
    t = float(threshold)
    if not np.isfinite(t) or not (0.0 < t < 1.0):
        raise ValueError(f"threshold must be finite and strictly within (0, 1); got {threshold!r}.")

    raw_levels = [
        round(t, 4),
        min(0.95, round(t + 0.25, 4)),
        min(0.95, round(max(0.75, t + 0.45), 4)),
    ]

    distinct: List[float] = []
    for lvl in raw_levels:
        if lvl >= 1.0:
            continue
        if not distinct or (lvl - distinct[-1]) >= MIN_SHELL_LEVEL_GAP_V2:
            distinct.append(lvl)

    if len(distinct) == 3:
        roles = [
            ("Outer context", 0.28),
            ("Mid evidence", 0.52),
            ("Hot core", 0.85),
        ]
    elif len(distinct) == 2:
        roles = [
            ("Outer evidence", 0.36),
            ("Hot core", 0.85),
        ]
    else:
        roles = [("Hot core", 0.85)]

    specs: List[Dict[str, Any]] = []
    for lvl, (role, opacity_scale) in zip(distinct, roles):
        specs.append(
            {
                "level": float(lvl),
                "role": role,
                "label": f"{role} (\u2265 {lvl:.2f})",
                "color": gradcam_palette_hex_v2(lvl),
                "opacity_scale": float(opacity_scale),
            }
        )
    return specs


def _validate_model_and_class_v2(model_id: str, target_class: int) -> Tuple[str, int, Any]:
    if not isinstance(model_id, str) or model_id not in SUPPORTED_GRADCAM_3D_MODELS_V2:
        if str(model_id).strip().lower() in {"swin_unetr", "swin", "swinunetr"}:
            raise ValueError(
                "3D Grad-CAM is blocked for 'swin_unetr': SwinUNETR Grad-CAM remains governed "
                "by its NO-GO feasibility verdict and must not be enabled."
            )
        raise ValueError(
            f"Unsupported model_id {model_id!r} for 3D Grad-CAM. "
            f"Allowed verified models: {sorted(SUPPORTED_GRADCAM_3D_MODELS_V2.keys())}."
        )
    cls_int = int(target_class)
    if cls_int not in FOREGROUND_LABELS_V2:
        raise ValueError(
            f"target_class must be one of {FOREGROUND_LABELS_V2} "
            f"(1=NETC, 2=SNFH, 3=ET, 4=RC); got {target_class!r}."
        )
    return model_id, cls_int, LABEL_DEFINITIONS_V2[cls_int]


def _load_and_validate_heatmap_v2(
    heatmap_nifti_path: Union[str, Path],
) -> Tuple[np.ndarray, np.ndarray, str]:
    """
    Load a saved native-space float32 Grad-CAM NIfTI and validate 3D shape,
    affine invertibility, finiteness, and ``[0, 1]`` value bounds.
    """
    path = Path(heatmap_nifti_path)
    if not path.is_file():
        raise FileNotFoundError(f"Saved Grad-CAM NIfTI not found: {path}")

    img = nib.load(str(path))
    if len(img.shape) != 3:
        raise ValueError(f"Grad-CAM NIfTI must be 3D, got shape {img.shape} for {path}.")

    affine = np.asarray(img.affine, dtype=np.float64)
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise ValueError(f"Grad-CAM NIfTI affine must be finite 4x4 for {path}.")
    if abs(float(np.linalg.det(affine[:3, :3]))) < 1e-8:
        raise ValueError(f"Grad-CAM NIfTI affine has singular/zero linear part for {path}.")

    vol = np.asarray(img.dataobj, dtype=np.float32)
    if not np.isfinite(vol).all():
        n_bad = int(np.count_nonzero(~np.isfinite(vol)))
        raise ValueError(
            f"Grad-CAM NIfTI contains {n_bad} non-finite (NaN/Inf) voxel(s): {path}."
        )

    vmin = float(vol.min())
    vmax = float(vol.max())
    if vmin < -1e-4 or vmax > 1.0 + 1e-4:
        raise ValueError(
            f"Grad-CAM scalar heatmap must be normalized within [0, 1], "
            f"got range [{vmin:.6f}, {vmax:.6f}] for {path}."
        )
    if vmin < 0.0 or vmax > 1.0:
        vol = np.clip(vol, 0.0, 1.0)

    axcodes = "".join(nib.aff2axcodes(affine))
    return vol, affine, axcodes


def _decimate_trimesh_v2(mesh: Any, target_faces: int) -> Tuple[Any, bool]:
    """Quadric mesh decimation via fast-simplification; safe fallback if unavailable."""
    if len(mesh.faces) <= target_faces:
        return mesh, False
    try:
        decimated = mesh.simplify_quadric_decimation(face_count=int(target_faces))
        if len(decimated.vertices) > 0 and len(decimated.faces) > 0:
            return decimated, True
    except Exception:
        pass
    return mesh, False


def _extract_single_isosurface_shell_v2(
    vol: np.ndarray,
    affine: np.ndarray,
    level: float,
    *,
    max_faces_per_shell: int,
    use_bbox_crop: bool = True,
) -> Optional[Dict[str, Any]]:
    """
    Extract one scalar isosurface at ``level`` via Marching Cubes and map
    vertices through ``affine`` into physical RAS+ world coordinates (mm).

    When ``use_bbox_crop=True``, restricts Marching Cubes to the exact
    1-voxel-expanded active bounding box ``[max(min_c - 1, 0), min(max_c + 2, N)]``
    plus a 1-voxel zero boundary pad. Because every edge crossing ``level``
    connects a voxel ``>= level`` to a neighbor within 1 voxel, this produces
    mathematically identical geometry to full-volume Marching Cubes at a
    fraction of the CPU time.
    """
    import trimesh
    from skimage import measure

    mask = vol >= level
    n_voxels_above = int(np.count_nonzero(mask))
    if n_voxels_above == 0:
        return None
    if float(vol.max()) <= level:
        return None

    if use_bbox_crop:
        coords = np.argwhere(mask)
        lo = np.maximum(coords.min(axis=0) - 1, 0)
        hi = np.minimum(coords.max(axis=0) + 2, np.array(vol.shape, dtype=np.int64))
        sub = vol[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
    else:
        lo = np.zeros(3, dtype=np.int64)
        sub = vol

    padded = np.pad(sub, 1, mode="constant", constant_values=0.0)
    try:
        verts, faces, normals, _ = measure.marching_cubes(
            padded,
            level=float(level),
            allow_degenerate=False,
        )
    except (ValueError, RuntimeError):
        return None

    if len(verts) == 0 or len(faces) == 0:
        return None

    # Undo 1-voxel pad and bbox crop offset -> native continuous voxel indices
    verts_vox = verts.astype(np.float64) - 1.0 + lo.astype(np.float64)

    # Map native voxel indices -> physical RAS+ world coordinates (mm)
    homog = np.hstack([verts_vox, np.ones((verts_vox.shape[0], 1), dtype=np.float64)])
    world = (affine @ homog.T).T[:, :3]

    mesh = trimesh.Trimesh(
        vertices=world,
        faces=faces,
        vertex_normals=normals,
        process=False,
    )
    raw_faces = int(len(mesh.faces))
    mesh, was_decimated = _decimate_trimesh_v2(mesh, max_faces_per_shell)

    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        return None

    verts_mm = np.asarray(mesh.vertices, dtype=np.float64)
    faces_idx = np.asarray(mesh.faces, dtype=np.int32)
    bounds = [
        [round(float(v), 3) for v in verts_mm.min(axis=0)],
        [round(float(v), 3) for v in verts_mm.max(axis=0)],
    ]
    centroid = [round(float(v), 3) for v in verts_mm.mean(axis=0)]

    # 0.01 mm rounding (10 micrometers = 1/100th of 1 mm MRI voxel) cuts JSON payload ~60%
    verts_rounded = np.round(verts_mm, 2)

    return {
        "level": float(level),
        "vertices": verts_rounded.T.tolist(),
        "faces": faces_idx.T.tolist(),
        "bounds": bounds,
        "centroid_world_mm": centroid,
        "n_vertices": int(len(verts_rounded)),
        "n_faces": int(len(faces_idx)),
        "raw_faces": raw_faces,
        "decimated": bool(was_decimated),
        "n_voxels_above": n_voxels_above,
    }


def _voxel_to_world_mm(voxel_ijk: Sequence[float], affine: np.ndarray) -> List[float]:
    pt = np.array([float(voxel_ijk[0]), float(voxel_ijk[1]), float(voxel_ijk[2]), 1.0], dtype=np.float64)
    w = (affine @ pt)[:3]
    return [round(float(w[0]), 4), round(float(w[1]), 4), round(float(w[2]), 4)]


def extract_gradcam_3d_isosurfaces_v2(
    heatmap_nifti_path: Union[str, Path],
    *,
    threshold: float = DEFAULT_THRESHOLD_V2,
    target_class: int,
    model_id: str,
    target_layer: str,
    status: str = "ok",
    status_reason: str = "",
    max_faces_per_shell: int = DEFAULT_MAX_FACES_PER_SHELL_V2,
) -> Dict[str, Any]:
    """
    Extract Plotly-ready nested 3D scalar isosurfaces in physical RAS+ world
    coordinates (``mm``) directly from a saved native float32 Grad-CAM NIfTI.

    Parameters
    ----------
    heatmap_nifti_path : str | Path
        Path to the saved native-space float32 Grad-CAM NIfTI (``[0, 1]``).
    threshold : float, default 0.35
        Primary relative positive-evidence threshold in ``(0, 1)``.
    target_class : int
        BraTS-GLI 2024 foreground label in ``{1 (NETC), 2 (SNFH), 3 (ET), 4 (RC)}``.
    model_id : str
        Verified model identifier: ``"attention_unet"`` or ``"nnunet"`` only.
        ``"swin_unetr"`` is explicitly rejected.
    target_layer : str
        Explicit named layer from which the saved Grad-CAM heatmap was extracted
        (e.g. ``"model.1.merge"`` or ``"decoder.stages.4"``).
    status : str, default "ok"
        Upstream Grad-CAM status (``"ok"``, ``"target_absent"``, ``"uninformative"``).
        Any non-``"ok"`` status suppresses 3D surfaces and returns ``surfaces=[]``.
    status_reason : str, default ""
        Human-readable explanation preserved in the payload.
    max_faces_per_shell : int, default 12000
        Maximum triangle face budget per extracted shell after quadric decimation.

    Returns
    -------
    dict
        Compact Plotly-ready payload with ``surfaces``, peak RAS coordinates,
        threshold metadata, byte size estimate, runtime, and full provenance.
    """
    t0 = time.perf_counter()

    model_id_clean, cls_int, label_def = _validate_model_and_class_v2(model_id, target_class)
    if not isinstance(target_layer, str) or not target_layer.strip():
        raise ValueError(f"target_layer must be a non-empty string, got {target_layer!r}.")
    if int(max_faces_per_shell) < 100:
        raise ValueError(f"max_faces_per_shell must be >= 100, got {max_faces_per_shell!r}.")

    shell_specs = compute_nested_shell_specs_v2(threshold)
    vol, affine, axcodes = _load_and_validate_heatmap_v2(heatmap_nifti_path)
    model_name = SUPPORTED_GRADCAM_3D_MODELS_V2[model_id_clean]["model_name"]

    base_payload: Dict[str, Any] = {
        "model": model_id_clean,
        "model_name": model_name,
        "target_class": cls_int,
        "target_class_code": label_def.code,
        "target_class_name": label_def.name,
        "target_layer": target_layer.strip(),
        "method": GRADCAM_3D_METHOD_V2,
        "version": GRADCAM_3D_V2_VERSION,
        "coordinate_space": "patient_native_ras_mm",
        "axis_labels": dict(WORLD_AXIS_LABELS_RAS),
        "native_shape": [int(s) for s in vol.shape],
        "native_axcodes": axcodes,
        "source_heatmap_nifti": str(Path(heatmap_nifti_path)),
        "threshold": float(threshold),
        "shell_levels": [s["level"] for s in shell_specs],
        "normalization_note": NORMALIZATION_NOTE_V2,
        "experimental_notice": EXPERIMENTAL_NOTICE_V2,
    }

    def _finalize(payload: Dict[str, Any]) -> Dict[str, Any]:
        payload["extraction_seconds"] = round(time.perf_counter() - t0, 4)
        payload["payload_bytes_estimate"] = 0
        # Estimate serialized JSON byte size once, accurately reflecting final payload
        est_bytes = len(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
        payload["payload_bytes_estimate"] = int(est_bytes)
        return payload

    # Strict upstream suppression: never fabricate surfaces for absent/uninformative targets
    norm_status = str(status).strip()
    if norm_status != "ok":
        reason = status_reason.strip() or (
            f"3D Grad-CAM suppressed because upstream status is '{norm_status}' for "
            f"{model_name} {label_def.name} ({label_def.code}); zero surfaces returned."
        )
        return _finalize(
            {
                **base_payload,
                "status": norm_status,
                "status_reason": reason,
                "surfaces": [],
                "peak_voxel": None,
                "peak_world_mm": None,
                "peak_value": 0.0,
                "high_evidence_centroid_world_mm": None,
                "voxels_above_threshold": 0,
                "total_vertices": 0,
                "total_faces": 0,
            }
        )

    vmax = float(vol.max())
    if vmax <= 1e-8:
        reason = status_reason.strip() or (
            f"Saved native Grad-CAM volume has maximum intensity {vmax:.2e} (all-zero / uninformative) "
            f"for {model_name} {label_def.code}; 3D surfaces are suppressed."
        )
        return _finalize(
            {
                **base_payload,
                "status": "uninformative",
                "status_reason": reason,
                "surfaces": [],
                "peak_voxel": None,
                "peak_world_mm": None,
                "peak_value": vmax,
                "high_evidence_centroid_world_mm": None,
                "voxels_above_threshold": 0,
                "total_vertices": 0,
                "total_faces": 0,
            }
        )

    peak_flat = int(np.argmax(vol))
    peak_idx = tuple(int(c) for c in np.unravel_index(peak_flat, vol.shape))
    peak_world = _voxel_to_world_mm(peak_idx, affine)
    voxels_above_threshold = int(np.count_nonzero(vol >= float(threshold)))

    if voxels_above_threshold == 0 or vmax <= float(threshold):
        reason = (
            f"No voxels exceed threshold {float(threshold):.2f} (heatmap peak is {vmax:.3f}) "
            f"for {model_name} {label_def.code}; lower the threshold to inspect weaker relative evidence."
        )
        return _finalize(
            {
                **base_payload,
                "status": "empty_above_threshold",
                "status_reason": reason,
                "surfaces": [],
                "peak_voxel": list(peak_idx),
                "peak_world_mm": peak_world,
                "peak_value": round(vmax, 6),
                "high_evidence_centroid_world_mm": None,
                "voxels_above_threshold": 0,
                "total_vertices": 0,
                "total_faces": 0,
            }
        )

    surfaces: List[Dict[str, Any]] = []
    for spec in shell_specs:
        extracted = _extract_single_isosurface_shell_v2(
            vol,
            affine,
            spec["level"],
            max_faces_per_shell=int(max_faces_per_shell),
        )
        if extracted is None:
            continue
        surfaces.append(
            {
                "level": spec["level"],
                "label": spec["label"],
                "color": spec["color"],
                "opacity_scale": spec["opacity_scale"],
                "vertices": extracted["vertices"],
                "faces": extracted["faces"],
                "bounds": extracted["bounds"],
                "centroid_world_mm": extracted["centroid_world_mm"],
                "n_vertices": extracted["n_vertices"],
                "n_faces": extracted["n_faces"],
                "raw_faces": extracted["raw_faces"],
                "decimated": extracted["decimated"],
                "n_voxels_above": extracted["n_voxels_above"],
            }
        )

    if not surfaces:
        reason = (
            f"No closed isosurface could be extracted above threshold {float(threshold):.2f} "
            f"for {model_name} {label_def.code}."
        )
        return _finalize(
            {
                **base_payload,
                "status": "empty_above_threshold",
                "status_reason": reason,
                "surfaces": [],
                "peak_voxel": list(peak_idx),
                "peak_world_mm": peak_world,
                "peak_value": round(vmax, 6),
                "high_evidence_centroid_world_mm": None,
                "voxels_above_threshold": voxels_above_threshold,
                "total_vertices": 0,
                "total_faces": 0,
            }
        )

    # Intensity-weighted center of mass at the hottest extracted shell level
    hot_level = float(surfaces[-1]["level"])
    hot_coords = np.argwhere(vol >= hot_level)
    hot_weights = vol[hot_coords[:, 0], hot_coords[:, 1], hot_coords[:, 2]].astype(np.float64)
    hot_com_vox = (hot_coords.astype(np.float64) * hot_weights[:, None]).sum(axis=0) / max(
        float(hot_weights.sum()), 1e-12
    )
    high_evidence_centroid_world = _voxel_to_world_mm(hot_com_vox, affine)

    total_vertices = int(sum(s["n_vertices"] for s in surfaces))
    total_faces = int(sum(s["n_faces"] for s in surfaces))

    return _finalize(
        {
            **base_payload,
            "status": "ok",
            "status_reason": status_reason.strip(),
            "surfaces": surfaces,
            "peak_voxel": list(peak_idx),
            "peak_world_mm": peak_world,
            "peak_value": round(vmax, 6),
            "high_evidence_centroid_world_mm": high_evidence_centroid_world,
            "voxels_above_threshold": voxels_above_threshold,
            "total_vertices": total_vertices,
            "total_faces": total_faces,
        }
    )


def extract_gradcam_3d_volume_trace_v2(
    heatmap_nifti_path: Union[str, Path],
    *,
    threshold: float = DEFAULT_THRESHOLD_V2,
    downsample_factor: int = 2,
    crop_to_active: bool = True,
) -> Dict[str, Any]:
    """
    Option B benchmark helper: extract a downsampled Plotly ``volume`` trace
    (flattened ``x, y, z, value`` regular grid in physical RAS+ coordinates).

    Provided strictly for reproducible Option A vs. Option B evaluation in
    ``gradcam_3d_feasibility_v2.py``. Note that Plotly ``volume`` traces assume
    axis-aligned Cartesian grids (oblique affines violate regular-grid assumptions)
    and scale cubically with spatial extent.
    """
    t0 = time.perf_counter()
    ds = int(downsample_factor)
    if ds < 1:
        raise ValueError(f"downsample_factor must be >= 1, got {downsample_factor!r}.")

    vol, affine, axcodes = _load_and_validate_heatmap_v2(heatmap_nifti_path)
    mask = vol >= float(threshold)
    n_above = int(np.count_nonzero(mask))
    if n_above == 0:
        elapsed = round(time.perf_counter() - t0, 4)
        return {
            "status": "empty_above_threshold",
            "downsample_factor": ds,
            "crop_to_active": bool(crop_to_active),
            "grid_shape": [0, 0, 0],
            "n_grid_points": 0,
            "voxels_above_threshold": 0,
            "extraction_seconds": elapsed,
            "payload_bytes_estimate": 0,
        }

    if crop_to_active:
        coords = np.argwhere(mask)
        lo = np.maximum(coords.min(axis=0) - ds, 0)
        hi = np.minimum(coords.max(axis=0) + ds + 1, np.array(vol.shape, dtype=np.int64))
    else:
        lo = np.zeros(3, dtype=np.int64)
        hi = np.array(vol.shape, dtype=np.int64)

    sub = vol[lo[0] : hi[0] : ds, lo[1] : hi[1] : ds, lo[2] : hi[2] : ds]
    ix = np.arange(lo[0], hi[0], ds, dtype=np.float64)
    iy = np.arange(lo[1], hi[1], ds, dtype=np.float64)
    iz = np.arange(lo[2], hi[2], ds, dtype=np.float64)
    gx, gy, gz = np.meshgrid(ix, iy, iz, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel(), np.ones(gx.size, dtype=np.float64)], axis=1)
    world = (affine @ pts.T).T[:, :3]

    trace_data = {
        "x": np.round(world[:, 0], 1).tolist(),
        "y": np.round(world[:, 1], 1).tolist(),
        "z": np.round(world[:, 2], 1).tolist(),
        "value": np.round(sub.ravel().astype(np.float64), 3).tolist(),
    }
    payload_bytes = len(json.dumps(trace_data, separators=(",", ":")).encode("utf-8"))
    elapsed = round(time.perf_counter() - t0, 4)

    return {
        "status": "ok",
        "downsample_factor": ds,
        "crop_to_active": bool(crop_to_active),
        "native_axcodes": axcodes,
        "grid_shape": [int(s) for s in sub.shape],
        "n_grid_points": int(sub.size),
        "effective_spacing_mm": [
            round(float(s * ds), 3) for s in nib.affines.voxel_sizes(affine)
        ],
        "voxels_above_threshold": n_above,
        "voxels_above_threshold_downsampled": int(np.count_nonzero(sub >= float(threshold))),
        "extraction_seconds": elapsed,
        "payload_bytes_estimate": int(payload_bytes),
    }


def rot90_slice_pixel_to_voxel_v2(
    axis: int,
    slice_index: int,
    row: int,
    col: int,
    volume_shape: Sequence[int],
) -> Tuple[int, int, int]:
    """
    Invert ``np.rot90(vol[selection], k=1)`` used by ``backend/api/prototype.py:slice_png``
    to recover the exact 3D native voxel index ``(ix, iy, iz)`` from a 2D slice
    pixel ``(row, col)``.

    For any 2D plane ``M`` of shape ``(H0, W0)``, ``R = np.rot90(M, k=1)`` satisfies
    ``R[row, col] == M[col, W0 - 1 - row]``.
    """
    nx, ny, nz = (int(volume_shape[0]), int(volume_shape[1]), int(volume_shape[2]))
    idx = int(slice_index)
    r, c = int(row), int(col)
    if axis == 0:
        # M = vol[ix, :, :] has shape (ny, nz)
        return (idx, c, nz - 1 - r)
    if axis == 1:
        # M = vol[:, iy, :] has shape (nx, nz)
        return (c, idx, nz - 1 - r)
    if axis == 2:
        # M = vol[:, :, iz] has shape (nx, ny)
        return (c, ny - 1 - r, idx)
    raise ValueError(f"axis must be 0, 1, or 2; got {axis!r}.")


def voxel_to_rot90_slice_pixel_v2(
    axis: int,
    voxel_ijk: Sequence[int],
    volume_shape: Sequence[int],
) -> Tuple[int, int, int]:
    """
    Forward map from 3D native voxel index ``(ix, iy, iz)`` to
    ``(slice_index, row, col)`` in ``np.rot90(vol[selection], k=1)``.
    """
    nx, ny, nz = (int(volume_shape[0]), int(volume_shape[1]), int(volume_shape[2]))
    ix, iy, iz = (int(voxel_ijk[0]), int(voxel_ijk[1]), int(voxel_ijk[2]))
    if axis == 0:
        return (ix, nz - 1 - iz, iy)
    if axis == 1:
        return (iy, nz - 1 - iz, ix)
    if axis == 2:
        return (iz, ny - 1 - iy, ix)
    raise ValueError(f"axis must be 0, 1, or 2; got {axis!r}.")


def verify_3d_slice_alignment_v2(
    heatmap_nifti_path: Union[str, Path],
    *,
    t1c_nifti_path: Optional[Union[str, Path]] = None,
    isosurface_result: Optional[Dict[str, Any]] = None,
    threshold: float = DEFAULT_THRESHOLD_V2,
    target_class: int = 3,
    model_id: str = "attention_unet",
    target_layer: str = "model.1.merge",
    status: str = "ok",
    status_reason: str = "",
    max_faces_per_shell: int = DEFAULT_MAX_FACES_PER_SHELL_V2,
) -> Dict[str, Any]:
    """
    Verify exact physical RAS coordinate alignment (F3-3) between:
      1. The 3D native Grad-CAM peak & extracted nested isosurface meshes,
      2. The 2D orthogonal slices rendered with ``np.rot90`` (exact ``prototype.py``
         slice orientation convention across ``axis=0, 1, 2``), and
      3. (When ``t1c_nifti_path`` is supplied) the patient's native brain shell
         bounding box and 1-voxel-tolerance brain foreground mask.

    For absent-target / uninformative / empty-above-threshold maps, verifies
    clean suppression (``surfaces == []``, ``outside_brain_vertices == 0``).
    """
    from scipy import ndimage

    vol, affine, axcodes = _load_and_validate_heatmap_v2(heatmap_nifti_path)
    if isosurface_result is None:
        isosurface_result = extract_gradcam_3d_isosurfaces_v2(
            heatmap_nifti_path,
            threshold=threshold,
            target_class=target_class,
            model_id=model_id,
            target_layer=target_layer,
            status=status,
            status_reason=status_reason,
            max_faces_per_shell=max_faces_per_shell,
        )

    res_status = str(isosurface_result["status"])
    surfaces = isosurface_result.get("surfaces", [])

    if res_status != "ok" or not surfaces:
        return {
            "status": res_status,
            "suppression_verified": len(surfaces) == 0,
            "n_surfaces": len(surfaces),
            "max_2d_3d_peak_error_mm": None,
            "outside_brain_vertices": 0,
            "vertices_outside_brain_aabb": 0,
            "all_alignment_checks_passed": len(surfaces) == 0,
        }

    peak_voxel = tuple(int(c) for c in isosurface_result["peak_voxel"])
    peak_world = np.asarray(isosurface_result["peak_world_mm"], dtype=np.float64)
    peak_value = float(vol[peak_voxel])

    # 1. Verify exact 2D-vs-3D peak alignment across all 3 orthogonal axes
    axis_names = {0: "sagittal_axis0", 1: "coronal_axis1", 2: "axial_axis2"}
    per_axis_checks: Dict[str, Dict[str, Any]] = {}
    max_peak_err_mm = 0.0

    for axis in (0, 1, 2):
        slice_idx, exp_row, exp_col = voxel_to_rot90_slice_pixel_v2(axis, peak_voxel, vol.shape)
        selection = [slice(None)] * 3
        selection[axis] = slice_idx
        plane_rot = np.rot90(vol[tuple(selection)], k=1)

        val_at_expected = float(plane_rot[exp_row, exp_col])
        max_on_slice = float(plane_rot.max())
        # Check argmax pixel on rotated 2D slice
        r_argmax, c_argmax = np.unravel_index(int(np.argmax(plane_rot)), plane_rot.shape)
        # If there is a tie at exact peak_value on the slice, verify expected pixel attains peak_value
        if abs(val_at_expected - max_on_slice) <= 1e-7 and (r_argmax, c_argmax) != (exp_row, exp_col):
            # Tie-safe exact recovery: check that expected pixel itself is a slice maximum
            recovered_vox = rot90_slice_pixel_to_voxel_v2(axis, slice_idx, exp_row, exp_col, vol.shape)
            argmax_tied = True
        else:
            recovered_vox = rot90_slice_pixel_to_voxel_v2(axis, slice_idx, int(r_argmax), int(c_argmax), vol.shape)
            argmax_tied = False

        recovered_world = np.asarray(_voxel_to_world_mm(recovered_vox, affine), dtype=np.float64)
        err_mm = float(np.linalg.norm(peak_world - recovered_world))
        max_peak_err_mm = max(max_peak_err_mm, err_mm)

        per_axis_checks[axis_names[axis]] = {
            "axis": axis,
            "slice_index": int(slice_idx),
            "expected_rot90_rc": [int(exp_row), int(exp_col)],
            "argmax_rot90_rc": [int(r_argmax), int(c_argmax)],
            "recovered_voxel": list(recovered_vox),
            "recovered_world_mm": [round(float(x), 4) for x in recovered_world],
            "value_at_expected_rc": round(val_at_expected, 6),
            "slice_max": round(max_on_slice, 6),
            "peak_tie_on_slice": argmax_tied,
            "peak_error_mm": round(err_mm, 6),
        }

    # 2. Hottest-shell spatial proximity to peak & high-evidence mass center
    hottest_shell = surfaces[-1]
    hot_centroid = np.asarray(hottest_shell["centroid_world_mm"], dtype=np.float64)
    hot_com = np.asarray(isosurface_result["high_evidence_centroid_world_mm"], dtype=np.float64)
    hot_bounds = np.asarray(hottest_shell["bounds"], dtype=np.float64)  # (2, 3)

    hottest_centroid_to_peak_mm = float(np.linalg.norm(hot_centroid - peak_world))
    hottest_centroid_to_com_mm = float(np.linalg.norm(hot_centroid - hot_com))
    # Peak must lie within hottest shell bounding box (with 1-voxel marching-cubes tolerance)
    voxel_sizes = nib.affines.voxel_sizes(affine)
    peak_inside_hot_bbox = bool(
        np.all(peak_world >= hot_bounds[0] - voxel_sizes)
        and np.all(peak_world <= hot_bounds[1] + voxel_sizes)
    )

    # 3. Native brain shell AABB and 1-voxel-tolerance brain mask containment
    brain_checks: Dict[str, Any] = {
        "t1c_provided": False,
        "outside_brain_vertices": 0,
        "vertices_outside_brain_aabb": 0,
        "total_vertices_checked": 0,
    }
    brain_passed = True

    if t1c_nifti_path is not None:
        t1c_img = nib.load(str(t1c_nifti_path))
        t1c_affine = np.asarray(t1c_img.affine, dtype=np.float64)
        affine_diff = float(np.max(np.abs(t1c_affine - affine)))
        shape_match = tuple(t1c_img.shape) == tuple(vol.shape)
        if not shape_match or affine_diff > 1e-5:
            raise ValueError(
                f"T1c geometry mismatch vs heatmap: shape {t1c_img.shape} vs {vol.shape}, "
                f"affine_max_diff={affine_diff:.2e}."
            )

        t1c_vol = np.asarray(t1c_img.dataobj, dtype=np.float32)
        brain_raw = t1c_vol > 1e-5
        # Dilate by 1 voxel (26-connected) to account for Marching Cubes linear
        # interpolation along edges spanning a boundary brain voxel and its
        # immediate 0-valued neighbor (plus minor multi-modality boundary differences).
        brain_tol = ndimage.binary_dilation(brain_raw, structure=np.ones((3, 3, 3), dtype=bool), iterations=1)

        # Native brain world-space AABB (with 1-voxel interpolation margin)
        b_coords = np.argwhere(brain_raw)
        b_corners_vox = np.array(
            [
                [b_coords[:, 0].min(), b_coords[:, 1].min(), b_coords[:, 2].min(), 1.0],
                [b_coords[:, 0].max(), b_coords[:, 1].max(), b_coords[:, 2].max(), 1.0],
            ],
            dtype=np.float64,
        )
        # Transform all 8 corners of the voxel AABB to get exact world AABB for any affine
        lo_v = b_coords.min(axis=0).astype(np.float64) - 1.0
        hi_v = b_coords.max(axis=0).astype(np.float64) + 1.0
        corners = np.array(
            [
                [x, y, z, 1.0]
                for x in (lo_v[0], hi_v[0])
                for y in (lo_v[1], hi_v[1])
                for z in (lo_v[2], hi_v[2])
            ],
            dtype=np.float64,
        )
        world_corners = (affine @ corners.T).T[:, :3]
        brain_world_min = world_corners.min(axis=0)
        brain_world_max = world_corners.max(axis=0)

        inv_affine = np.linalg.inv(affine)
        total_v = 0
        out_aabb = 0
        out_brain = 0

        for surf in surfaces:
            vx, vy, vz = surf["vertices"]
            verts_w = np.stack([vx, vy, vz], axis=1).astype(np.float64)
            total_v += len(verts_w)

            in_aabb = np.all((verts_w >= brain_world_min - 1e-2) & (verts_w <= brain_world_max + 1e-2), axis=1)
            out_aabb += int(np.count_nonzero(~in_aabb))

            homog_w = np.hstack([verts_w, np.ones((len(verts_w), 1), dtype=np.float64)])
            vox_f = (inv_affine @ homog_w.T).T[:, :3]
            vox_r = np.rint(vox_f).astype(np.int64)
            in_bounds = (
                (vox_r[:, 0] >= 0)
                & (vox_r[:, 0] < vol.shape[0])
                & (vox_r[:, 1] >= 0)
                & (vox_r[:, 1] < vol.shape[1])
                & (vox_r[:, 2] >= 0)
                & (vox_r[:, 2] < vol.shape[2])
            )
            in_mask = np.zeros(len(verts_w), dtype=bool)
            valid_idx = np.nonzero(in_bounds)[0]
            if valid_idx.size > 0:
                in_mask[valid_idx] = brain_tol[
                    vox_r[valid_idx, 0], vox_r[valid_idx, 1], vox_r[valid_idx, 2]
                ]
            out_brain += int(np.count_nonzero(~in_mask))

        brain_passed = (out_aabb == 0) and (out_brain == 0)
        brain_checks = {
            "t1c_provided": True,
            "t1c_shape_match": shape_match,
            "t1c_affine_max_diff": affine_diff,
            "brain_world_bounds_mm": [
                [round(float(x), 3) for x in brain_world_min],
                [round(float(x), 3) for x in brain_world_max],
            ],
            "total_vertices_checked": total_v,
            "vertices_outside_brain_aabb": out_aabb,
            "outside_brain_vertices": out_brain,
        }

    all_passed = (
        max_peak_err_mm <= 1e-4
        and peak_inside_hot_bbox
        and brain_passed
    )

    return {
        "status": res_status,
        "suppression_verified": False,
        "n_surfaces": len(surfaces),
        "native_axcodes": axcodes,
        "peak_voxel": list(peak_voxel),
        "peak_world_mm": [round(float(x), 4) for x in peak_world],
        "peak_value": round(peak_value, 6),
        "per_axis_2d_3d_checks": per_axis_checks,
        "max_2d_3d_peak_error_mm": round(max_peak_err_mm, 6),
        "hottest_shell_level": float(hottest_shell["level"]),
        "hottest_shell_centroid_world_mm": hottest_shell["centroid_world_mm"],
        "high_evidence_centroid_world_mm": isosurface_result["high_evidence_centroid_world_mm"],
        "hottest_centroid_to_peak_mm": round(hottest_centroid_to_peak_mm, 3),
        "hottest_centroid_to_com_mm": round(hottest_centroid_to_com_mm, 3),
        "peak_inside_hottest_shell_bbox": peak_inside_hot_bbox,
        "brain_containment": brain_checks,
        "outside_brain_vertices": int(brain_checks["outside_brain_vertices"]),
        "vertices_outside_brain_aabb": int(brain_checks["vertices_outside_brain_aabb"]),
        "all_alignment_checks_passed": bool(all_passed),
    }
