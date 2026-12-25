"""Standalone comprehensive case-level 3-model comparison PDF report builder.

Produces one self-contained research PDF covering all three frozen Fold 0 models
(Attention U-Net M3E, nnU-Net v2, SwinUNETR) for a single MRI scan/run.

Design guarantees:
- Pure read-only report generation: NEVER launches model inference, Grad-CAM,
  or registration; strictly summarizes already-computed artifacts on the run.
- Honest coverage reporting: explicitly badges Complete 3-Model Report (3/3) vs.
  Partial Run Report (N/3) and lists every model's status in fixed order without
  ever reusing another model's mask or metrics.
- Canonical BraTS-GLI 2024 5-label conventions: ET (#FF3B30), NETC (#00E5FF),
  SNFH (#FFD700), RC (#A855F7); derived TC = NETC + ET and WT = NETC + SNFH + ET
  strictly excluding RC.
"""
from __future__ import annotations

import io
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence
from xml.sax.saxutils import escape

import nibabel as nib
import numpy as np
from PIL import Image, ImageColor
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas as rl_canvas
from reportlab.platypus import (
    Image as RLImage,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

log = logging.getLogger(__name__)

# Fixed canonical model presentation order across all tables and panels.
MODEL_ORDER: tuple[str, ...] = ("attention_unet", "nnunet", "swin_unetr")

# Canonical model metadata fallback matching backend/services/corrected_inference.py.
DEFAULT_MODEL_SPECS: dict[str, dict[str, Any]] = {
    "attention_unet": {
        "name": "Attention U-Net M3E",
        "short_name": "Attention U-Net",
        "checkpoint": "M3E · epoch 17",
        "default_sha256": "469023f6bdd36877f8ecde3dbff91280a5c7c05e61da3efb9a5696f5f458d600",
        "gradcam_supported": True,
        "gradcam_target_layer": "model.1.merge",
    },
    "nnunet": {
        "name": "nnU-Net v2",
        "short_name": "nnU-Net v2",
        "checkpoint": "Original 50-epoch pilot",
        "default_sha256": "db920fce0a5570266c49a2a0d3a58f59c84447c421347bffd95477ff476d3b80",
        "gradcam_supported": True,
        "gradcam_target_layer": "decoder.stages.4",
    },
    "swin_unetr": {
        "name": "SwinUNETR",
        "short_name": "SwinUNETR",
        "checkpoint": "Scratch baseline · epoch 28",
        "default_sha256": "f9f694f131babd529e9e8d2feec1c73ace9a7b31797fb4fa2440de16fac72692",
        "gradcam_supported": False,
        "gradcam_target_layer": None,
    },
}

# Canonical BraTS-GLI 2024 foreground compartments (mutually exclusive).
CANONICAL_COMPARTMENTS: tuple[dict[str, Any], ...] = (
    {"value": 3, "code": "ET", "name": "Enhancing Tissue", "color": "#FF3B30"},
    {"value": 1, "code": "NETC", "name": "Non-Enhancing Tumor Core", "color": "#00E5FF"},
    {"value": 2, "code": "SNFH", "name": "Surrounding Non-Enhancing FLAIR Hyperintensity", "color": "#FFD700"},
    {"value": 4, "code": "RC", "name": "Resection Cavity", "color": "#A855F7"},
)
CLASS_BY_VALUE: dict[int, dict[str, Any]] = {item["value"]: item for item in CANONICAL_COMPARTMENTS}
CLASS_BY_CODE: dict[str, dict[str, Any]] = {item["code"]: item for item in CANONICAL_COMPARTMENTS}

MODALITY_LABELS: tuple[tuple[str, str], ...] = (
    ("t1n", "T1n"),
    ("t1c", "T1c"),
    ("t2w", "T2w"),
    ("t2f", "T2-FLAIR"),
)

REFERENCE_REGION_SPECS: tuple[tuple[str, str], ...] = (
    ("ET", "Macro-4"),
    ("TC", "Macro-4 · NETC+ET"),
    ("WT", "Macro-4 · NETC+SNFH+ET"),
    ("RC", "Macro-4"),
    ("NETC", "Component"),
    ("SNFH", "Component"),
)

VALID_STATUSES = frozenset({"completed", "running", "queued", "failed", "not_run", "unavailable"})
GRADCAM_ALLOWED_MODELS = frozenset({"attention_unet", "nnunet"})

_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_GUIDE_PATH = _ROOT / "data" / "measurement_guide.json"


@dataclass(frozen=True)
class GradCAMReportEntry:
    """One already-completed experimental Grad-CAM result for inclusion in the PDF."""

    model_id: str
    target_class: int
    target_class_code: str
    target_class_name: str
    target_layer: str
    status: str
    status_reason: str = ""
    n_support_voxels: int = 0
    n_active_windows: int = 0
    raw_max: float = 0.0
    runtime_seconds: float | None = None
    device: str = ""
    checkpoint_sha256: str = ""
    experimental_notice: str = ""
    heatmap_path: Path | None = None


@dataclass(frozen=True)
class ModelRunEntry:
    """Normalized run-time state and already-computed artifacts for one model."""

    model_id: str
    display_name: str
    checkpoint_label: str
    status: str  # completed | running | queued | failed | not_run | unavailable
    job_id: str | None = None
    error: str | None = None
    result: Mapping[str, Any] | None = None
    prediction_path: Path | None = None
    gradcam_entries: tuple[GradCAMReportEntry, ...] = field(default_factory=tuple)
    expected_sha256: str = ""


class _NumberedFooterCanvas(rl_canvas.Canvas):
    """ReportLab canvas adding consistent research-scope footer and Page X of Y numbering."""

    def __init__(self, *args: Any, footer_left: str = "", margin_pt: float = 14 * mm, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict[str, Any]] = []
        self._footer_left = footer_left
        self._margin_pt = margin_pt

    def showPage(self) -> None:
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        total_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_footer(total_pages)
            super().showPage()
        super().save()

    def _draw_footer(self, total_pages: int) -> None:
        page_w = self._pagesize[0]
        self.saveState()
        self.setStrokeColor(colors.HexColor("#CBD5E1"))
        self.setLineWidth(0.5)
        self.line(self._margin_pt, 12.2 * mm, page_w - self._margin_pt, 12.2 * mm)
        self.setFont("Helvetica", 7.8)
        self.setFillColor(colors.HexColor("#475569"))
        self.drawString(self._margin_pt, 8.2 * mm, self._footer_left)
        self.drawRightString(page_w - self._margin_pt, 8.2 * mm, f"Page {self._pageNumber} of {total_pages}")
        self.restoreState()


def _load_default_guide() -> dict[str, Any]:
    try:
        return json.loads(_DEFAULT_GUIDE_PATH.read_text(encoding="utf-8"))
    except Exception:
        log.warning("Could not load measurement_guide.json from %s; using minimal defaults.", _DEFAULT_GUIDE_PATH)
        return {"regions": {}, "terms": {}}


def _abbreviate_sha(sha: str | None) -> str:
    if not sha:
        return "—"
    cleaned = sha.strip()
    if len(cleaned) <= 18:
        return cleaned
    return f"{cleaned[:12]}…{cleaned[-6:]}"


def _format_status_label(entry: ModelRunEntry) -> str:
    if entry.status == "completed":
        return "Completed"
    if entry.status == "running":
        return "Running"
    if entry.status == "queued":
        return "Queued"
    if entry.status == "failed":
        reason = (entry.error or "Unknown failure").strip()
        return f"Failed: {reason}"
    if entry.status == "unavailable":
        return "Unavailable"
    return "Not run"


def _normalize_gradcam_entries(
    model_id: str,
    raw_entries: Any,
    job_id: str | None,
    output_dir: Path | None,
) -> tuple[GradCAMReportEntry, ...]:
    """Extract only already-completed Grad-CAM entries for supported models."""
    if model_id not in GRADCAM_ALLOWED_MODELS or not raw_entries:
        return ()

    items: list[Any] = []
    if isinstance(raw_entries, Mapping):
        for cls_key, val in raw_entries.items():
            if isinstance(val, GradCAMReportEntry):
                items.append(val)
            elif isinstance(val, Mapping):
                merged = dict(val)
                merged.setdefault("target_class", cls_key)
                items.append(merged)
    elif isinstance(raw_entries, Sequence) and not isinstance(raw_entries, (str, bytes)):
        items.extend(raw_entries)

    normalized: list[GradCAMReportEntry] = []
    for item in items:
        if isinstance(item, GradCAMReportEntry):
            if item.model_id == model_id:
                normalized.append(item)
            continue
        if not isinstance(item, Mapping):
            continue
        # Handle prototype.py job["gradcam"][cls] envelope: {"state": "completed", "result": {...}}
        if "state" in item:
            if item.get("state") != "completed":
                continue
            payload = item.get("result")
            if not isinstance(payload, Mapping):
                continue
            heatmap_override = item.get("heatmap_path") or payload.get("heatmap_path")
        else:
            payload = item
            heatmap_override = payload.get("heatmap_path")

        try:
            cls_int = int(payload.get("target_class", item.get("target_class", 0)))
        except (TypeError, ValueError):
            continue
        if cls_int not in CLASS_BY_VALUE:
            continue

        cls_meta = CLASS_BY_VALUE[cls_int]
        default_layer = DEFAULT_MODEL_SPECS[model_id]["gradcam_target_layer"] or ""
        hm_path: Path | None = None
        if heatmap_override:
            hm_path = Path(heatmap_override)
        elif output_dir is not None and job_id:
            candidate = output_dir / job_id / f"gradcam_cls{cls_int}.nii.gz"
            if candidate.is_file():
                hm_path = candidate

        runtime_val = payload.get("runtime_seconds")
        try:
            runtime_float = float(runtime_val) if runtime_val is not None else None
        except (TypeError, ValueError):
            runtime_float = None

        normalized.append(
            GradCAMReportEntry(
                model_id=model_id,
                target_class=cls_int,
                target_class_code=str(payload.get("target_class_code") or cls_meta["code"]),
                target_class_name=str(payload.get("target_class_name") or cls_meta["name"]),
                target_layer=str(payload.get("target_layer") or default_layer),
                status=str(payload.get("status") or "unknown"),
                status_reason=str(payload.get("status_reason") or ""),
                n_support_voxels=int(payload.get("n_support_voxels") or 0),
                n_active_windows=int(payload.get("n_active_windows") or 0),
                raw_max=float(payload.get("raw_max") or 0.0),
                runtime_seconds=runtime_float,
                device=str(payload.get("device") or ""),
                checkpoint_sha256=str(payload.get("checkpoint_sha256") or ""),
                experimental_notice=str(payload.get("experimental_notice") or ""),
                heatmap_path=hm_path,
            )
        )

    normalized.sort(key=lambda e: e.target_class)
    return tuple(normalized)


def _normalize_model_entries(
    model_runs: Mapping[str, ModelRunEntry | Mapping[str, Any]] | Sequence[ModelRunEntry | Mapping[str, Any]],
    output_dir: Path | None,
) -> list[ModelRunEntry]:
    """Return exactly 3 ModelRunEntry records in canonical MODEL_ORDER."""
    raw_by_id: dict[str, ModelRunEntry | Mapping[str, Any]] = {}
    if isinstance(model_runs, Mapping):
        for key, val in model_runs.items():
            mid = val.model_id if isinstance(val, ModelRunEntry) else str(val.get("model_id") or val.get("model") or key)
            raw_by_id[mid] = val
    else:
        for val in model_runs:
            mid = val.model_id if isinstance(val, ModelRunEntry) else str(val.get("model_id") or val.get("model") or "")
            if mid:
                raw_by_id[mid] = val

    ordered: list[ModelRunEntry] = []
    for model_id in MODEL_ORDER:
        spec = DEFAULT_MODEL_SPECS[model_id]
        raw = raw_by_id.get(model_id)
        if raw is None:
            ordered.append(
                ModelRunEntry(
                    model_id=model_id,
                    display_name=spec["name"],
                    checkpoint_label=spec["checkpoint"],
                    status="not_run",
                    expected_sha256=spec["default_sha256"],
                )
            )
            continue
        if isinstance(raw, ModelRunEntry):
            status = raw.status if raw.status in VALID_STATUSES else "not_run"
            ordered.append(
                ModelRunEntry(
                    model_id=model_id,
                    display_name=raw.display_name or spec["name"],
                    checkpoint_label=raw.checkpoint_label or spec["checkpoint"],
                    status=status,
                    job_id=raw.job_id,
                    error=raw.error,
                    result=raw.result,
                    prediction_path=Path(raw.prediction_path) if raw.prediction_path else None,
                    gradcam_entries=raw.gradcam_entries,
                    expected_sha256=raw.expected_sha256 or spec["default_sha256"],
                )
            )
            continue

        status_raw = str(raw.get("status") or "not_run").strip().lower()
        status = status_raw if status_raw in VALID_STATUSES else "not_run"
        job_id = str(raw["job_id"]) if raw.get("job_id") else (str(raw["id"]) if raw.get("id") else None)
        result = raw.get("result") if status == "completed" and isinstance(raw.get("result"), Mapping) else None

        pred_path_raw = raw.get("prediction_path")
        pred_path: Path | None = Path(pred_path_raw) if pred_path_raw else None
        if pred_path is None and status == "completed" and output_dir is not None and job_id:
            candidate = output_dir / job_id / "prediction.nii.gz"
            if candidate.is_file():
                pred_path = candidate

        gc_raw = raw.get("gradcam_entries") if "gradcam_entries" in raw else raw.get("gradcam")
        gc_entries = _normalize_gradcam_entries(model_id, gc_raw, job_id, output_dir) if status == "completed" else ()

        ordered.append(
            ModelRunEntry(
                model_id=model_id,
                display_name=str(raw.get("display_name") or spec["name"]),
                checkpoint_label=str(raw.get("checkpoint_label") or spec["checkpoint"]),
                status=status,
                job_id=job_id,
                error=str(raw["error"]) if raw.get("error") else None,
                result=result,
                prediction_path=pred_path,
                gradcam_entries=gc_entries,
                expected_sha256=str(raw.get("expected_sha256") or spec["default_sha256"]),
            )
        )
    return ordered


def _extract_scan_geometry(
    mri_paths: Mapping[str, Path],
    entries: Sequence[ModelRunEntry],
) -> dict[str, Any]:
    """Read native shape, voxel spacing (mm), and orientation from MRI header or completed results."""
    ref_path = mri_paths.get("t1c") or mri_paths.get("t1n") or next(iter(mri_paths.values()), None)
    if ref_path is not None and ref_path.is_file():
        try:
            nii = nib.load(str(ref_path))
            shape = [int(x) for x in nii.shape[:3]]
            spacing = [float(x) for x in nib.affines.voxel_sizes(nii.affine)[:3]]
            orientation = "".join(nib.aff2axcodes(nii.affine))
            return {"shape": shape, "spacing_mm": spacing, "orientation": orientation}
        except Exception:
            log.debug("Could not read NIfTI header from %s", ref_path, exc_info=True)

    for entry in entries:
        if entry.status == "completed" and entry.result:
            shape = [int(x) for x in entry.result.get("shape", [])]
            spacing = [float(x) for x in entry.result.get("spacing_mm", [])]
            ori_raw = entry.result.get("orientation", [])
            orientation = "".join(ori_raw) if isinstance(ori_raw, (list, tuple)) else str(ori_raw or "Native")
            if shape:
                return {
                    "shape": shape,
                    "spacing_mm": spacing,
                    "orientation": orientation or "Native",
                }
    return {"shape": [], "spacing_mm": [], "orientation": "Native"}


def _gradcam_colormap_rgb(values: np.ndarray) -> np.ndarray:
    """Map normalized [0, 1] scalar heatmap values to perceptual dark-red -> orange -> yellow RGB."""
    v = np.clip(values, 0.0, 1.0)[..., None]
    r = np.where(
        v < 0.35,
        120.0 + (100.0 / 0.35) * v,
        np.where(v < 0.70, 220.0 + (30.0 / 0.35) * (v - 0.35), 250.0 + (5.0 / 0.30) * (v - 0.70)),
    )
    g = np.where(
        v < 0.35,
        10.0 + (40.0 / 0.35) * v,
        np.where(v < 0.70, 50.0 + (105.0 / 0.35) * (v - 0.35), 155.0 + (95.0 / 0.30) * (v - 0.70)),
    )
    b = np.where(
        v < 0.35,
        40.0 - (8.0 / 0.35) * v,
        np.where(v < 0.70, 32.0 - (12.0 / 0.35) * (v - 0.35), 20.0 + (145.0 / 0.30) * (v - 0.70)),
    )
    return np.concatenate([r, g, b], axis=-1)


def _window_t1c_slice(plane_2d: np.ndarray, bg_rgb: tuple[int, int, int] = (13, 20, 32)) -> np.ndarray:
    """Normalize a 2D axial MRI slice using shared 1st-99th percentile non-zero windowing -> RGB float32."""
    plane = np.rot90(np.asarray(plane_2d, dtype=np.float32))
    fg = plane[plane != 0]
    low, high = np.percentile(fg, (1, 99)) if fg.size else (0.0, 1.0)
    gray = np.clip((plane - low) / max(float(high - low), 1e-6), 0.0, 1.0) * 255.0
    rgb = np.repeat(gray[..., None], 3, axis=2)
    zero_mask = plane == 0
    rgb[zero_mask, 0] = float(bg_rgb[0])
    rgb[zero_mask, 1] = float(bg_rgb[1])
    rgb[zero_mask, 2] = float(bg_rgb[2])
    return rgb


def _resize_preserving_aspect(rgb_arr: np.ndarray, spacing_xy: Sequence[float], target_h: int = 210) -> Image.Image:
    raw_h, raw_w = rgb_arr.shape[:2]
    sp0 = max(float(spacing_xy[0]), 1e-6)
    sp1 = max(float(spacing_xy[1]), 1e-6)
    min_sp = min(sp0, sp1)
    # After np.rot90, axis 0 is original Y (dim 1) and axis 1 is original X (dim 0)
    scale_x = sp0 / min_sp
    scale_y = sp1 / min_sp
    aspect = (raw_w * scale_x) / max(raw_h * scale_y, 1e-6)
    target_w = max(72, min(260, int(round(target_h * aspect))))
    img = Image.fromarray(np.clip(rgb_arr, 0, 255).astype(np.uint8))
    return img.resize((target_w, target_h), Image.Resampling.BILINEAR)


def _build_matched_axial_panels(
    t1c_path: Path | None,
    entries: Sequence[ModelRunEntry],
) -> tuple[list[tuple[str, bytes]], int, int] | None:
    """Render Native T1c + each completed model's 5-label overlay on ONE shared axial slice.

    Returns ``([(panel_title, png_bytes), ...], slice_1based, total_slices)`` or ``None`` if no MRI exists.
    """
    if t1c_path is None or not t1c_path.is_file():
        return None
    t1c_nii = nib.load(str(t1c_path))
    n_slices = int(t1c_nii.shape[2])
    spacing_xy = nib.affines.voxel_sizes(t1c_nii.affine)[:2]

    loaded_masks: list[tuple[ModelRunEntry, np.ndarray]] = []
    union_fg: np.ndarray | None = None
    for entry in entries:
        if entry.status != "completed" or entry.prediction_path is None or not entry.prediction_path.is_file():
            continue
        try:
            mask_nii = nib.load(str(entry.prediction_path))
            mask_vol = np.asarray(mask_nii.dataobj)
            if mask_vol.shape[:3] != t1c_nii.shape[:3]:
                log.warning("Skipping preview for %s: mask shape %s != MRI shape %s", entry.model_id, mask_vol.shape, t1c_nii.shape)
                continue
            loaded_masks.append((entry, mask_vol))
            fg = mask_vol > 0
            union_fg = fg if union_fg is None else (union_fg | fg)
        except Exception:
            log.debug("Skipping preview mask load for %s", entry.model_id, exc_info=True)

    if union_fg is not None:
        fg_per_slice = np.count_nonzero(union_fg, axis=(0, 1))
        z_idx = int(np.argmax(fg_per_slice)) if int(fg_per_slice.max()) > 0 else (n_slices // 2)
    else:
        z_idx = n_slices // 2

    base_rgb = _window_t1c_slice(t1c_nii.dataobj[:, :, z_idx])

    def _to_png(rgb_arr: np.ndarray, nearest: bool = False) -> bytes:
        raw_h, raw_w = rgb_arr.shape[:2]
        sp0 = max(float(spacing_xy[0]), 1e-6)
        sp1 = max(float(spacing_xy[1]), 1e-6)
        min_sp = min(sp0, sp1)
        aspect = (raw_w * (sp0 / min_sp)) / max(raw_h * (sp1 / min_sp), 1e-6)
        target_h = 220
        target_w = max(72, min(260, int(round(target_h * aspect))))
        resample = Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR
        im = Image.fromarray(np.clip(rgb_arr, 0, 255).astype(np.uint8)).resize((target_w, target_h), resample)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return buf.getvalue()

    panels: list[tuple[str, bytes]] = [("Native T1c", _to_png(base_rgb, nearest=False))]
    alpha = 0.62
    for entry, mask_vol in loaded_masks:
        overlay_rgb = base_rgb.copy()
        labels_2d = np.rot90(mask_vol[:, :, z_idx])
        for comp in CANONICAL_COMPARTMENTS:
            region = labels_2d == comp["value"]
            if region.any():
                rgb = np.asarray(ImageColor.getrgb(comp["color"]), dtype=np.float32)
                overlay_rgb[region] = overlay_rgb[region] * (1.0 - alpha) + rgb * alpha
        panels.append((entry.display_name, _to_png(overlay_rgb, nearest=True)))

    return panels, z_idx + 1, n_slices


def _build_gradcam_thumbnail_png(
    t1c_path: Path,
    heatmap_path: Path,
    preferred_z_idx: int | None,
) -> tuple[bytes, int, int, bool] | None:
    """Render a matched axial Grad-CAM thumbnail for a verified `ok` heatmap.

    Uses ``preferred_z_idx`` when the heatmap has active signal (>= 0.05) on that slice;
    otherwise uses the slice of peak heatmap activation so valid 3D maps never look blank.
    Returns ``(png_bytes, slice_1based, total_slices, is_matched_case_slice)`` or ``None``.
    """
    if not t1c_path.is_file() or not heatmap_path.is_file():
        return None
    try:
        t1c_nii = nib.load(str(t1c_path))
        hm_nii = nib.load(str(heatmap_path))
        if hm_nii.shape[:3] != t1c_nii.shape[:3]:
            return None
        hm_vol = np.asarray(hm_nii.dataobj, dtype=np.float32)
        hm_vol = np.clip(np.nan_to_num(hm_vol, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0)
        if float(hm_vol.max()) < 0.05:
            return None

        n_slices = int(hm_vol.shape[2])
        matched_case_slice = False
        if preferred_z_idx is not None and 0 <= preferred_z_idx < n_slices and float(hm_vol[:, :, preferred_z_idx].max()) >= 0.05:
            z_idx = preferred_z_idx
            matched_case_slice = True
        else:
            slice_max = hm_vol.max(axis=(0, 1))
            z_idx = int(np.argmax(slice_max))

        base_rgb = _window_t1c_slice(t1c_nii.dataobj[:, :, z_idx])
        hm_2d = np.rot90(hm_vol[:, :, z_idx])
        active = hm_2d >= 0.05
        if active.any():
            heat_rgb = _gradcam_colormap_rgb(hm_2d)
            alpha = (hm_2d * 0.65)[..., None]
            base_rgb[active] = base_rgb[active] * (1.0 - alpha[active]) + heat_rgb[active] * alpha[active]

        spacing_xy = nib.affines.voxel_sizes(t1c_nii.affine)[:2]
        im = _resize_preserving_aspect(base_rgb, spacing_xy, target_h=170)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return buf.getvalue(), z_idx + 1, n_slices, matched_case_slice
    except Exception:
        log.debug("Skipping Grad-CAM thumbnail for %s", heatmap_path, exc_info=True)
        return None


def _compute_cross_model_agreement(entries: Sequence[ModelRunEntry]) -> dict[str, Any] | None:
    """Compute exact multi-model and pairwise agreement from saved completed masks (read-only)."""
    completed_with_masks: list[tuple[ModelRunEntry, np.ndarray]] = []
    ref_shape: tuple[int, ...] | None = None
    for entry in entries:
        if entry.status != "completed" or entry.prediction_path is None or not entry.prediction_path.is_file():
            continue
        try:
            vol = np.asarray(nib.load(str(entry.prediction_path)).dataobj)
        except Exception:
            log.debug("Could not read prediction mask for agreement: %s", entry.prediction_path, exc_info=True)
            continue
        if ref_shape is None:
            ref_shape = vol.shape[:3]
        elif vol.shape[:3] != ref_shape:
            return {"error": "Completed prediction masks have mismatched grid shapes; cross-model agreement unavailable."}
        completed_with_masks.append((entry, vol))

    if len(completed_with_masks) < 2:
        return None

    base = completed_with_masks[0][1]
    union_fg = base > 0
    unanimous = np.ones(base.shape, dtype=bool)
    for _, vol in completed_with_masks[1:]:
        union_fg |= vol > 0
        unanimous &= vol == base

    pairs: list[dict[str, Any]] = []
    for i in range(len(completed_with_masks)):
        for j in range(i + 1, len(completed_with_masks)):
            e_a, v_a = completed_with_masks[i]
            e_b, v_b = completed_with_masks[j]
            pair_fg = (v_a > 0) | (v_b > 0)
            pair_fg_agree = float(np.mean(v_a[pair_fg] == v_b[pair_fg])) if pair_fg.any() else None
            pair_whole_agree = float(np.mean(v_a == v_b))
            pairs.append(
                {
                    "model_a": e_a.model_id,
                    "model_a_name": e_a.display_name,
                    "model_b": e_b.model_id,
                    "model_b_name": e_b.display_name,
                    "foreground_agreement": pair_fg_agree,
                    "whole_volume_agreement": pair_whole_agree,
                }
            )

    return {
        "model_count": len(completed_with_masks),
        "models": [e.model_id for e, _ in completed_with_masks],
        "foreground_agreement": float(unanimous[union_fg].mean()) if union_fg.any() else None,
        "whole_volume_agreement": float(unanimous.mean()),
        "pairs": pairs,
    }


def _extract_model_volumes(entry: ModelRunEntry) -> dict[str, float] | None:
    """Return {ET, NETC, SNFH, RC, TC, WT} volumes in mL for a completed model, else None."""
    if entry.status != "completed" or not entry.result:
        return None
    vols = {code: 0.0 for code in ("ET", "NETC", "SNFH", "RC")}
    for item in entry.result.get("classes", []):
        code = str(item.get("code", "")).upper()
        if code in vols:
            vols[code] = float(item.get("volume_ml", 0.0))
    vols["TC"] = vols["NETC"] + vols["ET"]
    vols["WT"] = vols["NETC"] + vols["SNFH"] + vols["ET"]
    return vols


def _format_pct(val: float | None, decimals: int = 1, empty_text: str = "Both masks empty") -> str:
    if val is None:
        return empty_text
    return f"{val * 100.0:.{decimals}f}%"


def build_case_comparison_pdf(
    *,
    case_id: str,
    run_id: str,
    mri_paths: Mapping[str, str | Path],
    model_runs: Mapping[str, ModelRunEntry | Mapping[str, Any]] | Sequence[ModelRunEntry | Mapping[str, Any]],
    reference_supplied: bool | None = None,
    guide: Mapping[str, Any] | None = None,
    atlas_context: Mapping[str, Any] | None = None,
    agreement_summary: Mapping[str, Any] | None = None,
    output_dir: str | Path | None = None,
    generated_at: str | None = None,
) -> bytes:
    """Build a standalone, comprehensive case-level 3-model comparison PDF.

    Parameters
    ----------
    case_id:
        Patient / scan identifier (e.g. ``BraTS-GLI-02194-103``).
    run_id:
        Unique batch/run identifier shared by all model jobs on this scan.
    mri_paths:
        Mapping of modality code (``t1n``, ``t1c``, ``t2w``, ``t2f``) to NIfTI file path.
    model_runs:
        Mapping or sequence describing per-model status/results for ``attention_unet``,
        ``nnunet``, and ``swin_unetr``. Missing models are automatically listed as ``Not run``.
    reference_supplied:
        Explicit flag indicating whether a reference annotation mask was provided.
        If ``None``, inferred from whether any completed model carries ``reference_dice``
        or ``reference_error``.
    guide:
        Plain-language region & term definitions (defaults to ``data/measurement_guide.json``).
    atlas_context:
        Optional exploratory standard-brain atlas / registration context payload.
        Included in detail ONLY when ``atlas_context.get("verified") is True``.
    agreement_summary:
        Optional precomputed agreement dict; otherwise computed read-only from saved masks
        whenever ``>= 2`` completed models exist.
    output_dir:
        Optional root directory containing ``<job_id>/prediction.nii.gz`` and
        ``<job_id>/gradcam_cls<c>.nii.gz`` for automatic artifact resolution.
    generated_at:
        Optional UTC timestamp string for deterministic rendering in tests.

    Returns
    -------
    bytes
        Valid PDF document bytes suitable for inline preview or file download.
    """
    out_dir = Path(output_dir) if output_dir is not None else None
    norm_mri_paths = {k.lower(): Path(v) for k, v in mri_paths.items() if v}
    entries = _normalize_model_entries(model_runs, out_dir)
    guide_data = dict(guide) if guide is not None else _load_default_guide()
    regions_guide: Mapping[str, Sequence[str]] = guide_data.get("regions", {})
    terms_guide: Mapping[str, str] = guide_data.get("terms", {})

    geom = _extract_scan_geometry(norm_mri_paths, entries)
    completed_entries = [e for e in entries if e.status == "completed"]
    completed_count = len(completed_entries)
    timestamp_str = generated_at or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    if reference_supplied is None:
        reference_supplied = any(
            e.result is not None and ("reference_dice" in e.result or "reference_error" in e.result)
            for e in completed_entries
        )

    # Palette & typography
    navy = colors.HexColor("#0B2545")
    slate_900 = colors.HexColor("#0F172A")
    slate_700 = colors.HexColor("#334155")
    slate_600 = colors.HexColor("#475569")
    slate_300 = colors.HexColor("#CBD5E1")
    slate_200 = colors.HexColor("#E2E8F0")
    slate_50 = colors.HexColor("#F8FAFC")
    ice_bg = colors.HexColor("#F1F5F9")
    dark_canvas = colors.HexColor("#0D1420")

    emerald_bg = colors.HexColor("#ECFDF5")
    emerald_border = colors.HexColor("#34D399")
    emerald_text = colors.HexColor("#065F46")

    amber_bg = colors.HexColor("#FFFBEB")
    amber_border = colors.HexColor("#F59E0B")
    amber_text = colors.HexColor("#92400E")

    sky_bg = colors.HexColor("#F0F9FF")
    sky_border = colors.HexColor("#7DD3FC")

    brand_bg = colors.HexColor("#EFF6FF")
    brand_border = colors.HexColor("#BFDBFE")

    crimson_text = colors.HexColor("#991B1B")
    blue_text = colors.HexColor("#1E40AF")

    page_w, _ = A4
    margin = 14 * mm
    usable_w = page_w - 2 * margin

    base = getSampleStyleSheet()
    s_title = ParagraphStyle(
        "CVCaseTitle", parent=base["Title"], fontName="Helvetica-Bold", fontSize=16.5, leading=20,
        textColor=colors.white, alignment=0, spaceAfter=0,
    )
    s_subtitle = ParagraphStyle(
        "CVCaseSub", parent=base["BodyText"], fontName="Helvetica", fontSize=8.8, leading=12,
        textColor=colors.HexColor("#DBEAFE"), alignment=2, spaceAfter=0,
    )
    s_h2 = ParagraphStyle(
        "CVCaseH2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=10.8, leading=14,
        textColor=navy, spaceBefore=9, spaceAfter=3.5,
    )
    s_h3 = ParagraphStyle(
        "CVCaseH3", parent=base["Heading3"], fontName="Helvetica-Bold", fontSize=9.0, leading=12.2,
        textColor=slate_900, spaceBefore=5.5, spaceAfter=2.5,
    )
    s_body = ParagraphStyle(
        "CVCaseBody", parent=base["BodyText"], fontName="Helvetica", fontSize=8.4, leading=11.8,
        textColor=slate_900, spaceAfter=3.5,
    )
    s_small = ParagraphStyle(
        "CVCaseSmall", parent=base["BodyText"], fontName="Helvetica", fontSize=7.7, leading=10.6,
        textColor=slate_600, spaceAfter=2.5,
    )
    s_cell = ParagraphStyle(
        "CVCaseCell", parent=base["BodyText"], fontName="Helvetica", fontSize=7.9, leading=10.6,
        textColor=slate_900, spaceAfter=0,
    )
    s_cell_bold = ParagraphStyle("CVCaseCellBold", parent=s_cell, fontName="Helvetica-Bold")
    s_cell_muted = ParagraphStyle("CVCaseCellMuted", parent=s_cell, fontSize=7.3, leading=9.8, textColor=slate_600)
    s_mono = ParagraphStyle("CVCaseMono", parent=s_cell, fontName="Courier", fontSize=7.6, leading=10.2)
    s_mono_right = ParagraphStyle("CVCaseMonoRight", parent=s_mono, alignment=2)
    s_mono_small = ParagraphStyle("CVCaseMonoSmall", parent=s_mono, fontSize=7.0, leading=9.5, wordWrap="CJK")
    s_header_cell = ParagraphStyle(
        "CVCaseTblHdr", parent=s_cell_bold, textColor=colors.white, fontSize=7.9, leading=10.4,
    )
    s_header_right = ParagraphStyle("CVCaseTblHdrRight", parent=s_header_cell, alignment=2)
    s_warn = ParagraphStyle("CVCaseWarn", parent=s_small, fontName="Helvetica-Bold", textColor=amber_text, spaceAfter=0)
    s_ok_badge = ParagraphStyle("CVCaseOkBadge", parent=s_small, fontName="Helvetica-Bold", textColor=emerald_text, spaceAfter=0)
    s_panel_hdr = ParagraphStyle(
        "CVCasePanelHdr", parent=s_cell_bold, fontSize=7.8, leading=10, textColor=colors.white, alignment=1,
    )
    s_panel_sub = ParagraphStyle(
        "CVCasePanelSub", parent=s_small, fontSize=7.0, leading=9.2, textColor=colors.HexColor("#CBD5E1"), alignment=1, spaceAfter=0,
    )

    def p(text: str, style: ParagraphStyle = s_body) -> Paragraph:
        return Paragraph(escape(text), style)

    def callout_box(content: Paragraph | list[Paragraph], bg_color: Any, border_color: Any) -> Table:
        cell = content if isinstance(content, list) else [content]
        tbl = Table([[cell]], colWidths=[usable_w])
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), bg_color),
                    ("BOX", (0, 0), (-1, -1), 0.7, border_color),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ("LEFTPADDING", (0, 0), (-1, -1), 7.5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 7.5),
                ]
            )
        )
        return tbl

    def styled_table(
        headers: Sequence[str | Paragraph],
        rows: Sequence[Sequence[Any]],
        widths: Sequence[float],
        right_cols: Sequence[int] = (),
        extra_cmds: Sequence[tuple[Any, ...]] = (),
    ) -> Table:
        hdr_cells = [
            h if isinstance(h, Paragraph) else Paragraph(escape(h), s_header_right if idx in right_cols else s_header_cell)
            for idx, h in enumerate(headers)
        ]
        tbl = Table([hdr_cells, *rows], colWidths=list(widths), repeatRows=1, hAlign="LEFT")
        cmds: list[tuple[Any, ...]] = [
            ("BACKGROUND", (0, 0), (-1, 0), navy),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 4.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
            ("LEFTPADDING", (0, 0), (-1, -1), 5.5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5.5),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, slate_50]),
            ("LINEBELOW", (0, 0), (-1, -1), 0.4, slate_200),
            ("BOX", (0, 0), (-1, -1), 0.55, slate_300),
        ]
        for col in right_cols:
            cmds.append(("ALIGN", (col, 0), (col, -1), "RIGHT"))
        cmds.extend(extra_cmds)
        tbl.setStyle(TableStyle(cmds))
        return tbl

    story: list[Any] = []

    # ------------------------------------------------------------------
    # 0. Header Banner, Scope Bar, Coverage Badge & Scan Metadata Card
    # ------------------------------------------------------------------
    banner = Table(
        [[
            Paragraph("<b>CranioVision</b>", s_title),
            Paragraph(
                "<b>Comprehensive 3-Model Case Comparison Report</b><br/>"
                "Post-Treatment Glioma MRI · BraTS-GLI 2024 Five-Label Research Output",
                s_subtitle,
            ),
        ]],
        colWidths=[usable_w * 0.32, usable_w * 0.68],
    )
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), navy),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 9),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
                ("LEFTPADDING", (0, 0), (-1, -1), 11),
                ("RIGHTPADDING", (0, 0), (-1, -1), 11),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 4.5))

    story.append(
        callout_box(
            Paragraph(
                "RESEARCH USE ONLY — Automated Fold 0 development comparison across frozen checkpoints. "
                "Not cleared for clinical diagnosis, prognosis, or surgical planning.",
                s_warn,
            ),
            amber_bg,
            amber_border,
        )
    )
    story.append(Spacer(1, 4.5))

    if completed_count == len(MODEL_ORDER):
        coverage_box = callout_box(
            Paragraph(
                "Complete 3-Model Report (3/3 completed) — Attention U-Net M3E, nnU-Net v2, and SwinUNETR "
                "all completed on this scan.",
                s_ok_badge,
            ),
            emerald_bg,
            emerald_border,
        )
    else:
        incomplete_parts = [
            f"{e.display_name}: {_format_status_label(e)}"
            for e in entries
            if e.status != "completed"
        ]
        coverage_box = callout_box(
            Paragraph(
                f"Partial Run Report ({completed_count}/{len(MODEL_ORDER)} completed — "
                f"{escape('; '.join(incomplete_parts))}). Missing or failed models are never substituted.",
                s_warn,
            ),
            amber_bg,
            amber_border,
        )
    story.append(coverage_box)
    story.append(Spacer(1, 6))

    present_modalities = [label for key, label in MODALITY_LABELS if key in norm_mri_paths]
    seq_str = ", ".join(present_modalities) if present_modalities else "T1n, T1c, T2w, T2-FLAIR"
    shape_str = (
        f"{' × '.join(str(x) for x in geom['shape'])} voxels ({geom['orientation']})"
        if geom["shape"]
        else f"Native ({geom['orientation']})"
    )
    spacing_str = (
        f"{' × '.join(f'{x:.2f}' for x in geom['spacing_mm'])} mm"
        if geom["spacing_mm"]
        else "—"
    )
    ref_str = (
        "Supplied (evaluated in Section 4)"
        if reference_supplied
        else "Not supplied (Dice & HD95 unavailable)"
    )

    meta_rows = [
        [p("Case ID", s_cell_bold), p(case_id, s_mono), p("Run ID", s_cell_bold), p(run_id, s_mono)],
        [p("MRI Sequences", s_cell_bold), p(seq_str, s_cell), p("Physical Units", s_cell_bold), p("Volume: mL (1 mL = 1 cm³) · Distance: mm", s_cell)],
        [p("Native Grid", s_cell_bold), p(shape_str, s_mono), p("Voxel Spacing", s_cell_bold), p(spacing_str, s_mono)],
        [p("Reference Mask", s_cell_bold), p(ref_str, s_cell), p("Report Generated", s_cell_bold), p(timestamp_str, s_mono)],
    ]
    meta_tbl = Table(
        meta_rows,
        colWidths=[usable_w * 0.16, usable_w * 0.34, usable_w * 0.17, usable_w * 0.33],
    )
    meta_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), ice_bg),
                ("BOX", (0, 0), (-1, -1), 0.55, slate_300),
                ("INNERGRID", (0, 0), (-1, -1), 0.35, slate_200),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 5.5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5.5),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    story.append(meta_tbl)

    # ------------------------------------------------------------------
    # 1. Model Processing Status & Checkpoint Provenance Summary
    # ------------------------------------------------------------------
    status_rows: list[list[Any]] = []
    for entry in entries:
        device_str = str(entry.result.get("device", "")).upper() if entry.result and entry.result.get("device") else "—"
        sha_full = (
            str(entry.result.get("checkpoint_sha256", ""))
            if entry.result and entry.result.get("checkpoint_sha256")
            else entry.expected_sha256
        )
        status_label = _format_status_label(entry)
        if entry.status == "completed":
            st_style = ParagraphStyle("StOk", parent=s_cell_bold, textColor=emerald_text)
        elif entry.status == "failed":
            st_style = ParagraphStyle("StFail", parent=s_cell_bold, textColor=crimson_text)
        elif entry.status in ("running", "queued"):
            st_style = ParagraphStyle("StRun", parent=s_cell_bold, textColor=blue_text)
        else:
            st_style = ParagraphStyle("StIdle", parent=s_cell, textColor=slate_600)

        sha_display = _abbreviate_sha(sha_full) if entry.status == "completed" else f"{_abbreviate_sha(sha_full)} (expected)"
        status_rows.append(
            [
                p(entry.display_name, s_cell_bold),
                p(entry.checkpoint_label, s_cell),
                p(status_label, st_style),
                p(device_str, s_mono),
                p(sha_display, s_mono),
            ]
        )

    sec1_block = [
        p("1. Model Processing Status & Checkpoint Summary", s_h2),
        styled_table(
            ["Model", "Frozen Checkpoint", "Run Status", "Device", "Checkpoint SHA-256"],
            status_rows,
            [usable_w * 0.21, usable_w * 0.21, usable_w * 0.26, usable_w * 0.09, usable_w * 0.23],
        ),
        Spacer(1, 2.5),
        p(
            "All three models are always listed in fixed order. Incomplete or failed models are never substituted with "
            "another model's output, and exporting this report never launches inference. Full 64-character SHA-256 digests "
            "are recorded in Section 8.",
            s_small,
        ),
    ]
    story.append(KeepTogether(sec1_block))

    # ------------------------------------------------------------------
    # 2. Matched-Slice Multi-Model Segmentation Previews
    # ------------------------------------------------------------------
    t1c_path = norm_mri_paths.get("t1c") or norm_mri_paths.get("t1n")
    matched_preview = _build_matched_axial_panels(t1c_path, entries)
    shared_z_idx: int | None = None

    sec2_block: list[Any] = [p("2. Matched-Slice Multi-Model Segmentation Previews", s_h2)]
    if matched_preview is not None:
        panels, slice_one, total_slices = matched_preview
        shared_z_idx = slice_one - 1
        n_panels = len(panels)
        panel_slot_w = usable_w / max(n_panels, 1)
        max_img_w = panel_slot_w - 5 * mm
        max_img_h = 47 * mm if n_panels >= 4 else (52 * mm if n_panels == 3 else 55 * mm)

        hdr_row: list[Any] = []
        img_row: list[Any] = []
        for title, png_bytes in panels:
            rl_im = RLImage(io.BytesIO(png_bytes))
            scale = min(max_img_w / max(rl_im.imageWidth, 1), max_img_h / max(rl_im.imageHeight, 1))
            rl_im.drawWidth = rl_im.imageWidth * scale
            rl_im.drawHeight = rl_im.imageHeight * scale
            rl_im.hAlign = "CENTER"
            hdr_row.append(Paragraph(escape(title), s_panel_hdr))
            img_row.append(rl_im)

        preview_tbl = Table([hdr_row, img_row], colWidths=[panel_slot_w] * n_panels, hAlign="CENTER")
        preview_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), dark_canvas),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (-1, 0), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, 0), 3),
                    ("TOPPADDING", (0, 1), (-1, 1), 2),
                    ("BOTTOMPADDING", (0, 1), (-1, 1), 6),
                    ("LEFTPADDING", (0, 0), (-1, -1), 3),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                    ("LINEBEFORE", (1, 0), (-1, -1), 0.5, colors.HexColor("#1E293B")),
                    ("BOX", (0, 0), (-1, -1), 0.75, slate_700),
                ]
            )
        )
        sec2_block.append(preview_tbl)
        sec2_block.append(Spacer(1, 3.5))

        # Compact canonical 5-label swatch legend strip
        legend_cells: list[Any] = []
        legend_widths: list[float] = []
        legend_style_cmds: list[tuple[Any, ...]] = [
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 2.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
            ("LEFTPADDING", (0, 0), (-1, -1), 3),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("BACKGROUND", (0, 0), (-1, -1), slate_50),
            ("BOX", (0, 0), (-1, -1), 0.45, slate_200),
        ]
        for idx, comp in enumerate(CANONICAL_COMPARTMENTS):
            sw_col = idx * 2
            lbl_col = sw_col + 1
            legend_cells.append("")
            legend_cells.append(
                Paragraph(f"<b>{escape(comp['code'])}</b> ({comp['value']}) {escape(comp['name'])}", s_cell_muted)
            )
            legend_widths.extend([4.2 * mm, (usable_w - 4 * 4.2 * mm) / 4.0])
            legend_style_cmds.append(("BACKGROUND", (sw_col, 0), (sw_col, 0), colors.HexColor(comp["color"])))
        legend_tbl = Table([legend_cells], colWidths=legend_widths)
        legend_tbl.setStyle(TableStyle(legend_style_cmds))
        sec2_block.append(legend_tbl)
        sec2_block.append(Spacer(1, 2.5))

        if completed_count > 0:
            sec2_block.append(
                p(
                    f"Matched axial slice {slice_one} of {total_slices} (native MRI space; identical slice index, orientation, "
                    "T1c 1st–99th percentile windowing, and canonical 5-label colors across all shown panels; automatically "
                    "centered on peak union predicted foreground across completed models).",
                    s_small,
                )
            )
        else:
            sec2_block.append(
                p(
                    f"Native T1c midpoint axial slice {slice_one} of {total_slices}. No completed segmentation masks are "
                    "available yet on this run.",
                    s_small,
                )
            )
    else:
        sec2_block.append(
            callout_box(
                p("Native T1c MRI preview could not be rendered because the source T1c NIfTI file was not readable.", s_small),
                ice_bg,
                slate_300,
            )
        )
    story.append(KeepTogether(sec2_block))

    # ------------------------------------------------------------------
    # 3. Volumes & Plain-Language Definitions (All 3 Models Side-by-Side)
    # ------------------------------------------------------------------
    model_vols: dict[str, dict[str, float] | None] = {
        e.model_id: _extract_model_volumes(e) for e in entries
    }

    def _vol_cell(model_id: str, code: str) -> Paragraph:
        vmap = model_vols.get(model_id)
        if vmap is None:
            return Paragraph("—", s_mono_right)
        return Paragraph(f"{vmap.get(code, 0.0):.2f} mL", s_mono_right)

    comp_rows: list[list[Any]] = []
    comp_extra_cmds: list[tuple[Any, ...]] = []
    for row_idx, comp in enumerate(CANONICAL_COMPARTMENTS, start=1):
        code = comp["code"]
        term, meaning = regions_guide.get(code, (comp["name"], ""))
        comp_rows.append(
            [
                "",
                Paragraph(f"<b>{escape(term)} ({escape(code)})</b>", s_cell),
                p(meaning, s_cell),
                _vol_cell("attention_unet", code),
                _vol_cell("nnunet", code),
                _vol_cell("swin_unetr", code),
            ]
        )
        comp_extra_cmds.append(("BACKGROUND", (0, row_idx), (0, row_idx), colors.HexColor(comp["color"])))

    vol_col_w = 21.5 * mm
    color_col_w = 13.0 * mm
    comp_extra_cmds.extend([
        ("LEFTPADDING", (0, 0), (0, -1), 3.0),
        ("RIGHTPADDING", (0, 0), (0, -1), 3.0),
        ("ALIGN", (0, 0), (0, 0), "CENTER"),
    ])
    sec3a_block = [
        p("3. Predicted Volume Breakdown & Plain-Language Definitions (mL)", s_h2),
        p(
            "Volumes are reported in millilitres (1 mL = 1 cm³) on the scan's native voxel grid. "
            "Models that have not completed show '—'.",
            s_small,
        ),
        p("A. Four Mutually Exclusive Colored Compartments", s_h3),
        styled_table(
            ["Color", "Compartment", "Plain-language meaning", "Attention U-Net", "nnU-Net v2", "SwinUNETR"],
            comp_rows,
            [color_col_w, 32 * mm, usable_w - (color_col_w + 32 * mm + 3 * vol_col_w), vol_col_w, vol_col_w, vol_col_w],
            right_cols=(3, 4, 5),
            extra_cmds=comp_extra_cmds,
        ),
    ]
    story.append(KeepTogether(sec3a_block))

    combo_rows: list[list[Any]] = []
    for code, formula in (("TC", "NETC + ET"), ("WT", "NETC + SNFH + ET")):
        term, meaning = regions_guide.get(code, (code, ""))
        combo_rows.append(
            [
                Paragraph(f"<b>{escape(term)} ({escape(code)})</b>", s_cell),
                p(formula, s_mono),
                p(meaning, s_cell),
                _vol_cell("attention_unet", code),
                _vol_cell("nnunet", code),
                _vol_cell("swin_unetr", code),
            ]
        )

    sec3b_block = [
        p("B. Derived Combined Tumor Regions (Exclude Resection Cavity; Do Not Add to Compartments)", s_h3),
        styled_table(
            ["Combined Region", "Formula", "Plain-language meaning", "Attention U-Net", "nnU-Net v2", "SwinUNETR"],
            combo_rows,
            [29 * mm, 29.5 * mm, usable_w - (29 * mm + 29.5 * mm + 3 * vol_col_w), vol_col_w, vol_col_w, vol_col_w],
            right_cols=(3, 4, 5),
        ),
        Spacer(1, 2.5),
        p(
            "Important: Resection cavity (RC) is strictly excluded from both Tumor Core (TC = NETC + ET) and "
            "Whole Tumor (WT = NETC + SNFH + ET). Because TC and WT are derived sums of the colored compartments above, "
            "do not add them to compartment volumes.",
            s_small,
        ),
    ]
    story.append(KeepTogether(sec3b_block))

    # ------------------------------------------------------------------
    # 4. Reference Annotation Comparison (Requires Reference Mask)
    # ------------------------------------------------------------------
    sec4_block: list[Any] = [p("4. Comparison with Reference Annotation (Requires Reference Mask)", s_h2)]
    scored_entries = [e for e in completed_entries if e.result and "reference_dice" in e.result]
    ref_errors = [
        f"{e.display_name}: {e.result['reference_error']}"
        for e in completed_entries
        if e.result and e.result.get("reference_error") and "reference_dice" not in e.result
    ]

    if scored_entries:
        # Summary + per-region table across all 3 models
        ref_model_w = 43.5 * mm
        ref_region_w = usable_w - 3 * ref_model_w

        def _macro4_cell(entry: ModelRunEntry) -> Paragraph:
            if entry.status != "completed" or not entry.result:
                return Paragraph("—", s_cell_muted)
            if "macro4_dice" in entry.result:
                return Paragraph(
                    f"<font name='Courier-Bold'>{float(entry.result['macro4_dice']):.3f}</font><br/>"
                    "<font size='6.9' color='#475569'>Equal avg: ET, TC, WT, RC</font>",
                    s_cell,
                )
            if entry.result.get("reference_error"):
                return Paragraph(escape(str(entry.result["reference_error"])), s_cell_muted)
            return Paragraph("—", s_cell_muted)

        def _region_cell(entry: ModelRunEntry, code: str) -> Paragraph:
            if entry.status != "completed" or not entry.result or "reference_dice" not in entry.result:
                return Paragraph("—", s_cell_muted)
            ref_dice_map = entry.result.get("reference_dice", {})
            if code not in ref_dice_map:
                return Paragraph("—", s_cell_muted)
            dice_val = float(ref_dice_map[code])
            detail = (entry.result.get("reference_regions") or {}).get(code, {})
            hd95 = detail.get("hd95_mm")
            hd95_str = f"{float(hd95):.2f} mm" if hd95 is not None else "—"
            if detail and "pred_present" in detail and "ref_present" in detail:
                state_str = {
                    (True, True): "Both present",
                    (False, False): "Both empty",
                    (False, True): "Prediction empty (FN)",
                    (True, False): "Reference empty (FP)",
                }[bool(detail["pred_present"]), bool(detail["ref_present"])]
            else:
                state_str = "—"
            return Paragraph(
                f"<font name='Courier-Bold'>{dice_val:.3f}</font><font name='Courier'> · HD95 {escape(hd95_str)}</font><br/>"
                f"<font size='7.0' color='#475569'>{escape(state_str)}</font>",
                s_cell,
            )

        ref_rows: list[list[Any]] = [
            [
                Paragraph("<b>Macro-4 All-State Dice</b><br/><font size='7.0' color='#475569'>Single-scan summary</font>", s_cell),
                _macro4_cell(entries[0]),
                _macro4_cell(entries[1]),
                _macro4_cell(entries[2]),
            ]
        ]
        for code, group_label in REFERENCE_REGION_SPECS:
            if not any(e.result and code in e.result.get("reference_dice", {}) for e in scored_entries):
                continue
            term = regions_guide.get(code, (code, ""))[0]
            ref_rows.append(
                [
                    Paragraph(
                        f"<b>{escape(term)} ({escape(code)})</b><br/>"
                        f"<font size='7.0' color='#475569'>{escape(group_label)}</font>",
                        s_cell,
                    ),
                    _region_cell(entries[0], code),
                    _region_cell(entries[1], code),
                    _region_cell(entries[2], code),
                ]
            )

        ref_tbl = styled_table(
            ["Region / Metric", "Attention U-Net M3E", "nnU-Net v2", "SwinUNETR"],
            ref_rows,
            [ref_region_w, ref_model_w, ref_model_w, ref_model_w],
            extra_cmds=[
                ("BACKGROUND", (0, 1), (-1, 1), brand_bg),
                ("LINEBELOW", (0, 1), (-1, 1), 0.75, brand_border),
            ],
        )
        sec4_block.append(ref_tbl)
        sec4_block.append(Spacer(1, 4))
        sec4_block.append(
            callout_box(
                Paragraph(
                    "<b>Both-Empty Dice 1.000 &amp; HD95 (—) Rule:</b> Under BraTS All-State scoring, when neither the "
                    "reference annotation nor a model marks a region (<i>Both empty</i>), correctly predicting absence earns "
                    "Dice <b>1.000</b>. Boundary distance (HD95 in mm) requires surfaces in both masks and is unavailable "
                    "(<b>—</b>) whenever either mask is empty. <b>Single-scan caveat:</b> Reference scores describe this "
                    "scan only and do not represent expected accuracy on unseen patients.",
                    s_small,
                ),
                sky_bg,
                sky_border,
            )
        )
    elif ref_errors:
        sec4_block.append(
            callout_box(
                p("Reference mask scoring could not be completed: " + "; ".join(ref_errors), s_body),
                amber_bg,
                amber_border,
            )
        )
    else:
        msg = (
            "No reference annotation (ground-truth mask) was supplied for this scan, so overlap (Dice) and "
            "surface boundary distance (HD95 in mm) cannot be computed."
            if not reference_supplied
            else "A reference mask was supplied, but no completed model predictions are available yet to score against it."
        )
        sec4_block.append(callout_box(p(msg, s_body), ice_bg, slate_300))

    story.append(KeepTogether(sec4_block))

    # ------------------------------------------------------------------
    # 5. Cross-Model Comparison & Agreement
    # ------------------------------------------------------------------
    sec5_block: list[Any] = [p("5. Cross-Model Comparison & Agreement", s_h2)]
    agg: Mapping[str, Any] | None = agreement_summary
    if agg is None and completed_count >= 2:
        agg = _compute_cross_model_agreement(entries)

    if completed_count >= 2 and agg is not None and not agg.get("error"):
        fg_all = _format_pct(agg.get("foreground_agreement"), decimals=1, empty_text="All masks empty")
        whole_all = _format_pct(agg.get("whole_volume_agreement"), decimals=2, empty_text="—")
        m_cnt = int(agg.get("model_count") or completed_count)
        sec5_block.append(
            Paragraph(
                f"Across all <b>{m_cnt} completed models</b> on <font name='Courier'>{escape(case_id)}</font>: "
                f"predicted-region foreground consensus is <b>{escape(fg_all)}</b> "
                f"(whole-scan agreement including background: <b>{escape(whole_all)}</b>).",
                s_body,
            )
        )
        pairs = agg.get("pairs") or []
        if pairs:
            pair_rows = []
            for row in pairs:
                name_a = str(row.get("model_a_name") or DEFAULT_MODEL_SPECS.get(str(row.get("model_a", "")), {}).get("name", row.get("model_a", "")))
                name_b = str(row.get("model_b_name") or DEFAULT_MODEL_SPECS.get(str(row.get("model_b", "")), {}).get("name", row.get("model_b", "")))
                fg_p = _format_pct(row.get("foreground_agreement"), decimals=1, empty_text="Both masks empty")
                wh_p = _format_pct(row.get("whole_volume_agreement"), decimals=2, empty_text="—")
                pair_rows.append(
                    [
                        p(f"{name_a} vs. {name_b}", s_cell_bold),
                        Paragraph(escape(fg_p), s_mono_right),
                        Paragraph(escape(wh_p), s_mono_right),
                    ]
                )
            sec5_block.append(
                styled_table(
                    ["Completed Model Pair", "Foreground Agreement", "Whole-Scan Agreement"],
                    pair_rows,
                    [usable_w * 0.56, usable_w * 0.22, usable_w * 0.22],
                    right_cols=(1, 2),
                )
            )
            sec5_block.append(Spacer(1, 3.5))

        sec5_block.append(
            callout_box(
                Paragraph(
                    "<b>Interpreting Agreement (Agreement != Accuracy):</b> <i>Foreground agreement</i> measures the "
                    "percentage of voxels labeled identically among voxels marked non-background by any compared model. "
                    "<i>Whole-scan agreement</i> includes background voxels across the full 3D volume (typically &gt;95% "
                    "even when tumor borders differ). High cross-model agreement indicates architectural consistency, "
                    "not diagnostic accuracy — all models can agree on an incorrect boundary.",
                    s_small,
                ),
                ice_bg,
                slate_300,
            )
        )
    elif agg is not None and agg.get("error"):
        sec5_block.append(callout_box(p(str(agg["error"]), s_body), amber_bg, amber_border))
    else:
        sec5_block.append(
            callout_box(
                p(
                    f"Cross-model agreement requires at least 2 completed model predictions on the same scan "
                    f"({completed_count} of 3 completed in this run). Complete additional models to evaluate inter-model "
                    "foreground and whole-scan consensus.",
                    s_body,
                ),
                ice_bg,
                slate_300,
            )
        )
    story.append(KeepTogether(sec5_block))

    # ------------------------------------------------------------------
    # 6. Available Experimental Grad-CAM Results (Already Completed Only)
    # ------------------------------------------------------------------
    all_gc_entries: list[tuple[ModelRunEntry, GradCAMReportEntry]] = []
    for entry in entries:
        if entry.status != "completed" or entry.model_id not in GRADCAM_ALLOWED_MODELS:
            continue
        for gc in entry.gradcam_entries:
            all_gc_entries.append((entry, gc))

    sec6_heading = p("6. Available Experimental Grad-CAM Results (Opt-In, Already Completed Only)", s_h2)
    if all_gc_entries:
        gc_rows: list[list[Any]] = []
        ok_thumbs: list[tuple[str, str, bytes]] = []
        for entry, gc in all_gc_entries:
            status_txt = gc.status
            if gc.status != "ok" and gc.status_reason:
                status_txt = f"{gc.status} — {gc.status_reason}"
            rt_str = f"{gc.runtime_seconds:.1f} s" if gc.runtime_seconds is not None else "—"
            stats_str = f"{gc.n_support_voxels:,} vox · {gc.n_active_windows} win · {rt_str}"
            gc_rows.append(
                [
                    p(entry.display_name, s_cell_bold),
                    p(f"{gc.target_class_code} ({gc.target_class}) — {gc.target_class_name}", s_cell),
                    p(gc.target_layer, s_mono),
                    p(status_txt, s_cell),
                    p(stats_str, s_mono),
                ]
            )
            # Strictly render thumbnails ONLY for verified `ok` maps (never target_absent / uninformative)
            if gc.status == "ok" and gc.heatmap_path is not None and t1c_path is not None:
                thumb = _build_gradcam_thumbnail_png(t1c_path, gc.heatmap_path, shared_z_idx)
                if thumb is not None:
                    png_bytes, z_one, z_tot, is_matched = thumb
                    slice_note = f"Matched axial Z={z_one}/{z_tot}" if is_matched else f"Peak axial Z={z_one}/{z_tot}"
                    ok_thumbs.append((f"{DEFAULT_MODEL_SPECS[entry.model_id]['short_name']} · {gc.target_class_code}", slice_note, png_bytes))

        gc_table = styled_table(
            ["Source Model", "Target Class", "Target Layer", "Status", "Support / Windows / Runtime"],
            gc_rows,
            [usable_w * 0.165, usable_w * 0.225, usable_w * 0.185, usable_w * 0.165, usable_w * 0.260],
        )
        gc_limits_box = callout_box(
            Paragraph(
                "<b>Experimental Grad-CAM Limitations:</b> Visual attribution maps show relative positive gradient "
                "evidence for a specific model and target class only; they are <b>experimental research outputs</b> "
                "and are not clinically validated for diagnosis, biopsy targeting, or surgical margins. "
                "<b>Suppressed targets</b> (<i>target_absent</i> / <i>uninformative</i>) never render fabricated overlays. "
                "<b>nnU-Net v2 single-view disclosure:</b> nnU-Net v2 Grad-CAM (<font name='Courier'>decoder.stages.4</font>) "
                "is computed on a single unflipped canonical view, whereas final nnU-Net v2 segmentation uses 8-view mirror TTA. "
                "<b>SwinUNETR withheld:</b> Grad-CAM is withheld for SwinUNETR (failed predeclared CPU runtime gate C8) "
                "and is never substituted from another model.",
                s_small,
            ),
            amber_bg,
            amber_border,
        )

        thumb_tables: list[Table] = []
        if ok_thumbs:
            # Arrange thumbnails in rows of up to 4 cleanly on a dark radiology bar
            chunk_size = min(4, len(ok_thumbs))
            for start in range(0, len(ok_thumbs), chunk_size):
                chunk = ok_thumbs[start : start + chunk_size]
                slot_w = usable_w / max(len(chunk), 1)
                max_w = slot_w - 5 * mm
                max_h = 36 * mm
                t_hdr: list[Any] = []
                t_img: list[Any] = []
                t_sub: list[Any] = []
                for title, sub, png_bytes in chunk:
                    im = RLImage(io.BytesIO(png_bytes))
                    scale = min(max_w / max(im.imageWidth, 1), max_h / max(im.imageHeight, 1))
                    im.drawWidth = im.imageWidth * scale
                    im.drawHeight = im.imageHeight * scale
                    im.hAlign = "CENTER"
                    t_hdr.append(Paragraph(escape(title), s_panel_hdr))
                    t_img.append(im)
                    t_sub.append(Paragraph(escape(sub), s_panel_sub))
                gc_thumb_tbl = Table([t_hdr, t_img, t_sub], colWidths=[slot_w] * len(chunk), hAlign="CENTER")
                gc_thumb_tbl.setStyle(
                    TableStyle(
                        [
                            ("BACKGROUND", (0, 0), (-1, -1), dark_canvas),
                            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                            ("TOPPADDING", (0, 0), (-1, 0), 4),
                            ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
                            ("TOPPADDING", (0, 1), (-1, 1), 1.5),
                            ("BOTTOMPADDING", (0, 1), (-1, 1), 1.5),
                            ("TOPPADDING", (0, 2), (-1, 2), 1.5),
                            ("BOTTOMPADDING", (0, 2), (-1, 2), 4),
                            ("LINEBEFORE", (1, 0), (-1, -1), 0.5, colors.HexColor("#1E293B")),
                            ("BOX", (0, 0), (-1, -1), 0.65, slate_700),
                        ]
                    )
                )
                thumb_tables.append(gc_thumb_tbl)

        if len(gc_rows) <= 4 and len(thumb_tables) <= 1:
            combined_gc: list[Any] = [sec6_heading, gc_table, Spacer(1, 4)]
            for tbl in thumb_tables:
                combined_gc.extend([tbl, Spacer(1, 3.5)])
            combined_gc.append(gc_limits_box)
            story.append(KeepTogether(combined_gc))
        else:
            story.append(KeepTogether([sec6_heading, gc_table]))
            story.append(Spacer(1, 4))
            for tbl in thumb_tables:
                story.append(KeepTogether([tbl, Spacer(1, 3.5)]))
            story.append(KeepTogether([gc_limits_box]))
    else:
        story.append(
            KeepTogether(
                [
                    sec6_heading,
                    callout_box(
                        Paragraph(
                            "No experimental Grad-CAM overlays were generated for this run. Opt-in Grad-CAM is supported only for "
                            "Attention U-Net M3E (<font name='Courier'>model.1.merge</font>) and nnU-Net v2 "
                            "(<font name='Courier'>decoder.stages.4</font>, single unflipped view), and is withheld for SwinUNETR. "
                            "Exporting this PDF never triggers Grad-CAM computation.",
                            s_body,
                        ),
                        ice_bg,
                        slate_300,
                    ),
                ]
            )
        )

    # ------------------------------------------------------------------
    # 7. Optional Exploratory Standard-Brain Atlas / Registration Context
    # ------------------------------------------------------------------
    sec7_block: list[Any] = [p("7. Exploratory Standard-Brain Atlas & Registration Context", s_h2)]
    if isinstance(atlas_context, Mapping) and atlas_context.get("verified") is True:
        template_ed = str(atlas_context.get("template_edition") or "MNI152NLin6Asym (1 mm)")
        atlas_name = str(atlas_context.get("atlas_name") or "Harvard-Oxford Cortical/Subcortical")
        threshold = str(atlas_context.get("threshold") or "max-prob thr25 (25%)")
        method = str(atlas_context.get("method") or "Verified registration")
        qc = atlas_context.get("qc_metrics") if isinstance(atlas_context.get("qc_metrics"), Mapping) else {}
        qc_parts = [f"{k}: {v}" for k, v in qc.items()] if qc else ["Verified per predeclared F2 QC criteria"]

        atlas_meta_rows = [
            [p("Template Edition", s_cell_bold), p(template_ed, s_mono), p("Atlas & Threshold", s_cell_bold), p(f"{atlas_name} ({threshold})", s_cell)],
            [p("Registration Method", s_cell_bold), p(method, s_cell), p("Verification QC", s_cell_bold), p("; ".join(qc_parts), s_cell)],
        ]
        atlas_tbl = Table(
            atlas_meta_rows,
            colWidths=[usable_w * 0.18, usable_w * 0.30, usable_w * 0.18, usable_w * 0.34],
        )
        atlas_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), ice_bg),
                    ("BOX", (0, 0), (-1, -1), 0.5, slate_300),
                    ("INNERGRID", (0, 0), (-1, -1), 0.35, slate_200),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5.5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5.5),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]
            )
        )
        sec7_block.append(atlas_tbl)

        regions_list = atlas_context.get("regions")
        if isinstance(regions_list, Sequence) and not isinstance(regions_list, (str, bytes)) and len(regions_list) > 0:
            sec7_block.append(Spacer(1, 3.5))
            reg_rows = []
            for r in regions_list[:8]:
                if isinstance(r, Mapping):
                    reg_rows.append(
                        [
                            p(str(r.get("region") or r.get("name") or "—"), s_cell_bold),
                            p(str(r.get("hemisphere") or "—"), s_cell),
                            p(str(r.get("compartment") or "—"), s_mono),
                            Paragraph(escape(str(r.get("overlap_summary") or r.get("overlap_pct") or "—")), s_mono_right),
                        ]
                    )
            if reg_rows:
                sec7_block.append(
                    styled_table(
                        ["Atlas Structure", "Hemisphere", "Compartment", "Exploratory Overlap"],
                        reg_rows,
                        [usable_w * 0.44, usable_w * 0.16, usable_w * 0.18, usable_w * 0.22],
                        right_cols=(3,),
                    )
                )

        sec7_block.append(Spacer(1, 3.5))
        sec7_block.append(
            callout_box(
                Paragraph(
                    f"<b>Exploratory Non-Clinical Atlas Scope:</b> Standard-brain alignment ({escape(template_ed)}, "
                    f"{escape(threshold)}) provides population-atlas context only. Postoperative resection cavities and "
                    "mass effect introduce registration uncertainty; atlas overlaps are NOT validated functional "
                    "localization or surgical-risk assessments. All volumetric and boundary metrics in Sections 3–5 "
                    "remain strictly in native patient MRI space.",
                    s_small,
                ),
                amber_bg,
                amber_border,
            )
        )
    else:
        reason_suffix = ""
        if isinstance(atlas_context, Mapping) and atlas_context.get("reason"):
            reason_suffix = f" ({atlas_context['reason']})"
        sec7_block.append(
            p(
                f"Standard-brain atlas context was not included / not verified for this run{reason_suffix}. "
                "All segmentation previews and quantitative measurements remain strictly in native patient MRI space.",
                s_small,
            )
        )
    story.append(KeepTogether(sec7_block))

    # ------------------------------------------------------------------
    # 8. Checkpoint Provenance, Limitations & Concise Glossary
    # ------------------------------------------------------------------
    prov_rows: list[list[Any]] = []
    for entry in entries:
        sha_full = (
            str(entry.result.get("checkpoint_sha256", ""))
            if entry.result and entry.result.get("checkpoint_sha256")
            else entry.expected_sha256
        )
        run_tag = "Executed in this run" if entry.status == "completed" else f"Not completed ({_format_status_label(entry)})"
        prov_rows.append(
            [
                p(entry.display_name, s_cell_bold),
                p(entry.checkpoint_label, s_cell),
                p(run_tag, s_cell_muted),
                p(sha_full or "—", s_mono_small),
            ]
        )

    sec8_prov_block = [
        p("8. Checkpoint Provenance & Scope Limitations", s_h2),
        styled_table(
            ["Model", "Checkpoint", "Run State", "Full Checkpoint SHA-256"],
            prov_rows,
            [usable_w * 0.17, usable_w * 0.22, usable_w * 0.17, usable_w * 0.44],
        ),
        Spacer(1, 4),
        callout_box(
            Paragraph(
                "<b>Scope &amp; Methodological Limitations:</b> "
                "(1) Research use only — frozen Fold 0 development checkpoints trained on BraTS-GLI 2024 post-treatment "
                "glioma scans; the Fold 0 outer test set remains strictly locked. "
                "(2) All volumetric (mL) and boundary (mm) metrics are computed in native patient MRI space. "
                "(3) Each model is shown independently side-by-side without ensembling. "
                "(4) Single-scan reference scores and cross-model agreement do not establish clinical accuracy on unseen patients.",
                s_small,
            ),
            brand_bg,
            brand_border,
        ),
    ]
    story.append(KeepTogether(sec8_prov_block))

    if terms_guide:
        glossary_items = list(terms_guide.items())
        glossary_block: list[Any] = [p("9. Concise Plain-Language Glossary", s_h2)]
        # Compact 2-column table keeps glossary tidy and avoids awkward orphan lines
        g_rows: list[list[Any]] = []
        half = (len(glossary_items) + 1) // 2
        left_col = glossary_items[:half]
        right_col = glossary_items[half:]
        for idx in range(half):
            lt, lm = left_col[idx]
            left_p = Paragraph(f"<b>{escape(lt)}:</b> {escape(lm)}", s_cell_muted)
            if idx < len(right_col):
                rt, rm = right_col[idx]
                right_p = Paragraph(f"<b>{escape(rt)}:</b> {escape(rm)}", s_cell_muted)
            else:
                right_p = Paragraph("", s_cell_muted)
            g_rows.append([left_p, right_p])
        g_tbl = Table(g_rows, colWidths=[usable_w * 0.5, usable_w * 0.5], hAlign="LEFT")
        g_tbl.setStyle(
            TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
                    ("LEFTPADDING", (0, 0), (0, -1), 0),
                    ("RIGHTPADDING", (0, 0), (0, -1), 6),
                    ("LEFTPADDING", (1, 0), (1, -1), 6),
                    ("RIGHTPADDING", (1, 0), (1, -1), 0),
                    ("LINEBELOW", (0, 0), (-1, -2), 0.3, slate_200),
                ]
            )
        )
        glossary_block.append(g_tbl)
        story.append(KeepTogether(glossary_block))

    # Build PDF with numbered footer canvas
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=margin,
        rightMargin=margin,
        topMargin=14 * mm,
        bottomMargin=17 * mm,
        title=f"CranioVision 3-Model Case Comparison Report — {case_id}",
        author="CranioVision Research Prototype",
    )
    footer_case = case_id if len(case_id) <= 44 else (case_id[:41] + "...")
    footer_left = f"CranioVision · Research use only — not for clinical diagnosis · {footer_case}"

    def _canvas_factory(*c_args: Any, **c_kwargs: Any) -> _NumberedFooterCanvas:
        return _NumberedFooterCanvas(*c_args, footer_left=footer_left, margin_pt=margin, **c_kwargs)

    doc.build(story, canvasmaker=_canvas_factory)
    return buffer.getvalue()


def build_case_comparison_pdf_from_run(
    *,
    run_id: str,
    run_jobs: Mapping[str, Mapping[str, Any]],
    output_dir: str | Path,
    guide: Mapping[str, Any] | None = None,
    atlas_context: Mapping[str, Any] | None = None,
    model_availability: Mapping[str, bool] | None = None,
    generated_at: str | None = None,
) -> bytes:
    """Convenience adapter for ``backend/api/prototype.py`` run/job state snapshots.

    Accepts a snapshot of ``jobs`` belonging to ``run_id`` (``{job_id: job_dict}``),
    never mutates it, never triggers inference or Grad-CAM, and returns PDF bytes.
    """
    matching = [
        (job_id, job)
        for job_id, job in run_jobs.items()
        if job.get("batch_id") == run_id or job_id == run_id
    ]
    if not matching:
        raise ValueError(f"No jobs found for run_id={run_id!r}.")

    first_job = matching[0][1]
    case_id = str(first_job["case_id"])
    mri_paths = dict(first_job.get("paths") or {})
    reference_supplied = first_job.get("reference") is not None

    by_model: dict[str, dict[str, Any]] = {}
    for job_id, job in matching:
        model_id = str(job["model"])
        entry = dict(job)
        entry["job_id"] = job_id
        by_model[model_id] = entry

    if model_availability is not None:
        for model_id in MODEL_ORDER:
            if model_id not in by_model and not model_availability.get(model_id, True):
                by_model[model_id] = {"model": model_id, "status": "unavailable"}

    return build_case_comparison_pdf(
        case_id=case_id,
        run_id=run_id,
        mri_paths=mri_paths,
        model_runs=by_model,
        reference_supplied=reference_supplied,
        guide=guide,
        atlas_context=atlas_context,
        output_dir=output_dir,
        generated_at=generated_at,
    )
