"""
CranioVision — Patient-Space 3D Grad-CAM Feasibility Benchmark & Alignment Proof (v2).

Evaluates Feature 3 (F3-1 .. F3-4) strictly on saved Fold 0 inner-validation
native float32 Grad-CAM NIfTI heatmaps from the two verified models
(Attention U-Net M3E and nnU-Net v2), using read-only raw T1c volumes for
native brain-shell containment verification.

Strictly adheres to project rules:
- Fold 0 inner validation ONLY (outer test strictly locked).
- SwinUNETR remains blocked per its NO-GO verdict.
- Read-only access to raw MRI data (configured via ``CRANIOVISION_DATA_DIR`` or
  ``data/raw/BraTS2024_small_dataset/``).
- Writes JSON summaries and alignment/benchmark figures under
  ``outputs/gradcam_3d_feasibility/``.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import nibabel as nib
import numpy as np

# Ensure repository root is importable when invoked as a script
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.cranovision.data.labels_v2 import LABEL_DEFINITIONS_V2
from src.cranovision.inference.gradcam_3d_v2 import (
    DEFAULT_MAX_FACES_PER_SHELL_V2,
    DEFAULT_THRESHOLD_V2,
    SUPPORTED_GRADCAM_3D_MODELS_V2,
    extract_gradcam_3d_isosurfaces_v2,
    extract_gradcam_3d_volume_trace_v2,
    gradcam_palette_rgb_v2,
    verify_3d_slice_alignment_v2,
    voxel_to_rot90_slice_pixel_v2,
)

RAW_DATA_ROOT = Path(
    os.getenv("CRANIOVISION_DATA_DIR", str(REPO_ROOT / "data" / "raw" / "BraTS2024_small_dataset"))
)
DEFAULT_OUT_DIR = REPO_ROOT / "outputs" / "gradcam_3d_feasibility"

# F3-2 predeclared performance budgets
BUDGET_MAX_SECONDS = 5.0
BUDGET_MAX_PAYLOAD_MB = 3.5
BUDGET_MAX_PAYLOAD_BYTES = int(BUDGET_MAX_PAYLOAD_MB * 1024 * 1024)
BUDGET_MAX_PEAK_ERROR_MM = 1.0

# Bounded benchmark suite: 20 saved Fold 0 inner-val native heatmaps
# (10 Attention U-Net M3E + 10 nnU-Net v2: 16 present across ET/RC/SNFH/NETC + 4 absent)
BENCHMARK_CASES: List[Tuple[str, str, int]] = [
    # BraTS-GLI-02194-103 — all 4 classes present in both models (same-patient cross-model comparison)
    ("attention_unet", "BraTS-GLI-02194-103", 1),
    ("attention_unet", "BraTS-GLI-02194-103", 2),
    ("attention_unet", "BraTS-GLI-02194-103", 3),
    ("attention_unet", "BraTS-GLI-02194-103", 4),
    ("nnunet", "BraTS-GLI-02194-103", 1),
    ("nnunet", "BraTS-GLI-02194-103", 2),
    ("nnunet", "BraTS-GLI-02194-103", 3),
    ("nnunet", "BraTS-GLI-02194-103", 4),
    # BraTS-GLI-02608-105 — focal ET & post-op RC in both models
    ("attention_unet", "BraTS-GLI-02608-105", 3),
    ("attention_unet", "BraTS-GLI-02608-105", 4),
    ("nnunet", "BraTS-GLI-02608-105", 3),
    ("nnunet", "BraTS-GLI-02608-105", 4),
    # BraTS-GLI-02092-103 — predicted-absent ET & NETC + present RC in both models
    ("attention_unet", "BraTS-GLI-02092-103", 1),
    ("attention_unet", "BraTS-GLI-02092-103", 3),
    ("attention_unet", "BraTS-GLI-02092-103", 4),
    ("nnunet", "BraTS-GLI-02092-103", 1),
    ("nnunet", "BraTS-GLI-02092-103", 3),
    ("nnunet", "BraTS-GLI-02092-103", 4),
    # BraTS-GLI-02609-101 — ultra-focal NETC (tests small-region fidelity vs. Option B downsampling)
    ("attention_unet", "BraTS-GLI-02609-101", 1),
    ("nnunet", "BraTS-GLI-02609-101", 1),
]


def _resolve_saved_heatmap_and_meta(model_id: str, case_id: str, target_class: int) -> Tuple[Path, Dict[str, Any]]:
    folder = (
        REPO_ROOT / "outputs" / "gradcam_m3e_feasibility"
        if model_id == "attention_unet"
        else REPO_ROOT / "outputs" / "gradcam_nnunet_feasibility"
    )
    ckpt_json = folder / "class_ckpts" / f"{case_id}_cls{target_class}.json"
    if not ckpt_json.is_file():
        raise FileNotFoundError(f"Missing saved class checkpoint metadata: {ckpt_json}")
    meta = json.loads(ckpt_json.read_text(encoding="utf-8"))
    code = LABEL_DEFINITIONS_V2[target_class].code
    hm_path = folder / "heatmaps" / f"{case_id}_cls{target_class}_{code}_gradcam_native.nii.gz"
    if not hm_path.is_file():
        raise FileNotFoundError(f"Missing saved native heatmap NIfTI: {hm_path}")
    return hm_path, meta


def _resolve_raw_t1c(case_id: str) -> Path:
    for ext in (".nii.gz", ".nii"):
        t1c_path = RAW_DATA_ROOT / case_id / f"{case_id}-t1c{ext}"
        if t1c_path.is_file():
            return t1c_path
    raise FileNotFoundError(
        f"Missing read-only raw T1c NIfTI (.nii or .nii.gz) for {case_id} under {RAW_DATA_ROOT}"
    )


def _gradcam_rgb_array(values: np.ndarray) -> np.ndarray:
    """Vectorized dark-red -> orange -> yellow palette matching prototype.py."""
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
    return np.clip(np.concatenate([r, g, b], axis=-1), 0, 255).astype(np.uint8)


def _render_alignment_figure(
    *,
    case_id: str,
    model_id: str,
    target_class: int,
    hm_path: Path,
    t1c_path: Path,
    iso_result: Dict[str, Any],
    align_result: Dict[str, Any],
    out_png: Path,
) -> None:
    """
    Generate a 4-panel 3D-vs-2D physical alignment verification PNG:
      - Panels 1-3: Axial, Coronal, Sagittal np.rot90 native T1c + Grad-CAM slices
        passing through the 3D peak voxel with crosshair & RAS mm readout.
      - Panel 4: 3D physical RAS world-coordinate projection showing the native
        brain contour, nested translucent scalar isosurfaces, and 3D peak marker.
    """
    t1c_img = nib.load(str(t1c_path))
    t1c_vol = np.asarray(t1c_img.dataobj, dtype=np.float32)
    affine = np.asarray(t1c_img.affine, dtype=np.float64)
    hm_vol = np.asarray(nib.load(str(hm_path)).dataobj, dtype=np.float32)

    peak_vox = iso_result["peak_voxel"]
    peak_w = iso_result["peak_world_mm"]
    code = iso_result["target_class_code"]
    model_name = iso_result["model_name"]

    fig = plt.figure(figsize=(16.5, 4.6), facecolor="#0d1420")
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.22], wspace=0.14)

    slice_specs = [
        (2, "Axial (z={idx})"),
        (1, "Coronal (y={idx})"),
        (0, "Sagittal (x={idx})"),
    ]
    for col_i, (axis, title_tpl) in enumerate(slice_specs):
        ax = fig.add_subplot(gs[0, col_i])
        ax.set_facecolor("#0d1420")
        s_idx, row_p, col_p = voxel_to_rot90_slice_pixel_v2(axis, peak_vox, hm_vol.shape)
        sel = [slice(None)] * 3
        sel[axis] = s_idx
        t1_plane = np.rot90(t1c_vol[tuple(sel)], k=1)
        hm_plane = np.rot90(hm_vol[tuple(sel)], k=1)

        fg = t1_plane[t1_plane != 0]
        lo, hi = np.percentile(fg, (1, 99)) if fg.size else (0.0, 1.0)
        gray = np.clip((t1_plane - lo) / max(hi - lo, 1e-6), 0.0, 1.0) * 255.0
        gray[t1_plane == 0] = 0.0
        rgb = np.repeat(gray[..., None], 3, axis=2)

        active = hm_plane >= 0.05
        if active.any():
            heat = _gradcam_rgb_array(hm_plane).astype(np.float32)
            alpha = (hm_plane * 0.72)[..., None]
            rgb[active] = rgb[active] * (1.0 - alpha[active]) + heat[active] * alpha[active]

        ax.imshow(np.clip(rgb, 0, 255).astype(np.uint8), interpolation="nearest")
        ax.axhline(row_p, color="#38bdf8", lw=0.8, ls="--", alpha=0.85)
        ax.axvline(col_p, color="#38bdf8", lw=0.8, ls="--", alpha=0.85)
        ax.scatter([col_p], [row_p], s=42, facecolors="none", edgecolors="#ffffff", linewidths=1.4, zorder=5)
        ax.set_title(title_tpl.format(idx=s_idx), color="#e2e8f0", fontsize=10, fontweight="bold", pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#334155")

    # Panel 4: 3D RAS physical space view (downsampled brain shell + nested Grad-CAM shells + peak)
    ax3d = fig.add_subplot(gs[0, 3], projection="3d")
    ax3d.set_facecolor("#0d1420")

    # Lightweight brain outline cloud from 4x-subsampled native T1c brain surface
    from scipy import ndimage
    brain_bin = t1c_vol > 1e-5
    brain_sub = brain_bin[::4, ::4, ::4]
    eroded = ndimage.binary_erosion(brain_sub)
    edge_pts = np.argwhere(brain_sub & ~eroded) * 4.0
    if len(edge_pts) > 0:
        homog_b = np.hstack([edge_pts, np.ones((len(edge_pts), 1))])
        world_b = (affine @ homog_b.T).T[:, :3]
        ax3d.scatter(
            world_b[:, 0], world_b[:, 1], world_b[:, 2],
            c="#94a3b8", s=0.7, alpha=0.12, depthshade=False,
        )

    # Plot nested scalar isosurfaces (lightly subsampled triangles if needed for matplotlib speed)
    for surf in iso_result["surfaces"]:
        vx, vy, vz = surf["vertices"]
        fi, fj, fk = surf["faces"]
        verts = np.stack([vx, vy, vz], axis=1)
        faces = np.stack([fi, fj, fk], axis=1)
        if len(faces) > 2500:
            step = max(1, len(faces) // 2500)
            faces = faces[::step]
        tris = verts[faces]
        poly = Poly3DCollection(
            tris,
            facecolor=surf["color"],
            edgecolor="none",
            alpha=min(0.85, surf["opacity_scale"] * 0.9),
        )
        ax3d.add_collection3d(poly)

    ax3d.scatter(
        [peak_w[0]], [peak_w[1]], [peak_w[2]],
        c="#38bdf8", edgecolors="#ffffff", s=55, linewidths=1.0, zorder=10,
        label="3D Peak (RAS mm)",
    )

    bounds = align_result["brain_containment"]["brain_world_bounds_mm"]
    ax3d.set_xlim(bounds[0][0], bounds[1][0])
    ax3d.set_ylim(bounds[0][1], bounds[1][1])
    ax3d.set_zlim(bounds[0][2], bounds[1][2])
    ax3d.set_xlabel("X (L \u2192 R mm)", color="#cbd5e1", fontsize=8, labelpad=2)
    ax3d.set_ylabel("Y (P \u2192 A mm)", color="#cbd5e1", fontsize=8, labelpad=2)
    ax3d.set_zlabel("Z (I \u2192 S mm)", color="#cbd5e1", fontsize=8, labelpad=2)
    ax3d.tick_params(colors="#94a3b8", labelsize=7)
    ax3d.xaxis.pane.fill = False
    ax3d.yaxis.pane.fill = False
    ax3d.zaxis.pane.fill = False
    ax3d.view_init(elev=22, azim=-55)
    ax3d.set_title(
        f"3D RAS Isosurfaces ({len(iso_result['surfaces'])} shells)\n"
        f"{iso_result['payload_bytes_estimate']/1024:.0f} KB · {iso_result['extraction_seconds']:.2f}s",
        color="#e2e8f0",
        fontsize=9.5,
        fontweight="bold",
        pad=4,
    )

    fig.suptitle(
        f"Patient-Space 3D-vs-2D Alignment Proof — {case_id} · {model_name} · {code} (layer: {iso_result['target_layer']})\n"
        f"Peak voxel {peak_vox} \u2194 RAS ({peak_w[0]:.1f}, {peak_w[1]:.1f}, {peak_w[2]:.1f}) mm | "
        f"2D/3D Peak Err: {align_result['max_2d_3d_peak_error_mm']:.3f} mm | "
        f"Outside-Brain Vertices: {align_result['outside_brain_vertices']}",
        color="#f8fafc",
        fontsize=10.5,
        fontweight="bold",
        y=0.99,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=160, bbox_inches="tight", facecolor="#0d1420")
    plt.close(fig)


def _render_option_comparison_chart(records: List[Dict[str, Any]], out_png: Path) -> None:
    """Plot Option A vs Option B (2x & 3x) JSON payload and extraction runtime across present maps."""
    active = [r for r in records if r["option_a"]["status"] == "ok"]
    labels = [
        f"{'M3E' if r['model_id'] == 'attention_unet' else 'nnU'}\n{r['case_id'][-9:]}\n{r['target_class_code']}"
        for r in active
    ]
    x = np.arange(len(active))
    w = 0.26

    a_kb = [r["option_a"]["payload_bytes_estimate"] / 1024.0 for r in active]
    b2_kb = [r["option_b_2x"]["payload_bytes_estimate"] / 1024.0 for r in active]
    b3_kb = [r["option_b_3x"]["payload_bytes_estimate"] / 1024.0 for r in active]

    a_s = [r["option_a"]["extraction_seconds"] for r in active]
    b2_s = [r["option_b_2x"]["extraction_seconds"] for r in active]
    b3_s = [r["option_b_3x"]["extraction_seconds"] for r in active]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15.5, 8.2), sharex=True)
    fig.patch.set_facecolor("#ffffff")

    ax1.bar(x - w, a_kb, width=w, color="#0284c7", label="Option A: Nested Scalar Isosurfaces (1.0 mm full-res, <=12k faces/shell)")
    ax1.bar(x, b2_kb, width=w, color="#f97316", label="Option B (2x cropped): Plotly Volume Trace (2.0 mm downsampled)")
    ax1.bar(x + w, b3_kb, width=w, color="#94a3b8", label="Option B (3x cropped): Plotly Volume Trace (3.0 mm downsampled)")
    ax1.axhline(BUDGET_MAX_PAYLOAD_MB * 1024.0, color="#dc2626", ls="--", lw=1.4, label=f"F3-2 Budget Limit ({BUDGET_MAX_PAYLOAD_MB:.1f} MB = {BUDGET_MAX_PAYLOAD_MB*1024:.0f} KB)")
    ax1.set_ylabel("Uncompressed JSON Payload (KB)", fontsize=10, fontweight="bold")
    ax1.set_title("Option A vs. Option B — Uncompressed JSON Payload Size Across 16 Present Fold 0 Heatmaps", fontsize=11.5, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8.5, framealpha=0.95)
    ax1.grid(axis="y", alpha=0.3)

    ax2.bar(x - w, a_s, width=w, color="#0284c7", label="Option A: Nested Isosurfaces (CPU)")
    ax2.bar(x, b2_s, width=w, color="#f97316", label="Option B (2x): Server Grid Packing (excludes client WebGL raycast!)")
    ax2.bar(x + w, b3_s, width=w, color="#94a3b8", label="Option B (3x): Server Grid Packing (excludes client WebGL raycast!)")
    ax2.axhline(BUDGET_MAX_SECONDS, color="#dc2626", ls="--", lw=1.4, label=f"F3-2 CPU Extraction Budget ({BUDGET_MAX_SECONDS:.1f} s)")
    ax2.set_ylabel("CPU Extraction Time (s)", fontsize=10, fontweight="bold")
    ax2.set_title(
        f"Server-Side CPU Extraction Time (Option A finishes full triangulation + decimation in <= {max(a_s):.2f} s)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.8)
    ax2.legend(loc="upper left", fontsize=8.5, framealpha=0.95)
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_feasibility_benchmark(
    out_dir: Path = DEFAULT_OUT_DIR,
    threshold: float = DEFAULT_THRESHOLD_V2,
    max_faces_per_shell: int = DEFAULT_MAX_FACES_PER_SHELL_V2,
) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, Any]] = []
    alignment_records: List[Dict[str, Any]] = []

    figure_targets = {
        ("attention_unet", "BraTS-GLI-02194-103", 3): "alignment_3d_vs_2d_attention_unet_02194_ET.png",
        ("nnunet", "BraTS-GLI-02194-103", 3): "alignment_3d_vs_2d_nnunet_02194_ET.png",
        ("attention_unet", "BraTS-GLI-02608-105", 4): "alignment_3d_vs_2d_attention_unet_02608_RC.png",
        ("nnunet", "BraTS-GLI-02194-103", 2): "alignment_3d_vs_2d_nnunet_02194_SNFH.png",
    }
    generated_figures: List[str] = []

    for model_id, case_id, target_class in BENCHMARK_CASES:
        hm_path, meta = _resolve_saved_heatmap_and_meta(model_id, case_id, target_class)
        t1c_path = _resolve_raw_t1c(case_id)
        code = LABEL_DEFINITIONS_V2[target_class].code
        target_layer = str(meta.get("target_layer_name", SUPPORTED_GRADCAM_3D_MODELS_V2[model_id]["default_target_layer"]))
        upstream_status = str(meta.get("status", "ok"))
        upstream_reason = str(meta.get("status_reason", ""))

        # Option A: Multi-level nested scalar isosurfaces
        iso = extract_gradcam_3d_isosurfaces_v2(
            hm_path,
            threshold=threshold,
            target_class=target_class,
            model_id=model_id,
            target_layer=target_layer,
            status=upstream_status,
            status_reason=upstream_reason,
            max_faces_per_shell=max_faces_per_shell,
        )

        # F3-3 Physical Coordinate Alignment Proof
        align = verify_3d_slice_alignment_v2(
            hm_path,
            t1c_nifti_path=t1c_path,
            isosurface_result=iso,
            threshold=threshold,
            target_class=target_class,
            model_id=model_id,
            target_layer=target_layer,
            status=upstream_status,
            status_reason=upstream_reason,
            max_faces_per_shell=max_faces_per_shell,
        )

        # Option B: Downsampled Plotly volume traces (2x and 3x cropped to active bbox)
        if upstream_status == "ok":
            vol_b2 = extract_gradcam_3d_volume_trace_v2(hm_path, threshold=threshold, downsample_factor=2, crop_to_active=True)
            vol_b3 = extract_gradcam_3d_volume_trace_v2(hm_path, threshold=threshold, downsample_factor=3, crop_to_active=True)
        else:
            vol_b2 = {"status": upstream_status, "n_grid_points": 0, "extraction_seconds": 0.0, "payload_bytes_estimate": 0}
            vol_b3 = {"status": upstream_status, "n_grid_points": 0, "extraction_seconds": 0.0, "payload_bytes_estimate": 0}

        if (model_id, case_id, target_class) in figure_targets and iso["status"] == "ok":
            png_path = out_dir / figure_targets[(model_id, case_id, target_class)]
            _render_alignment_figure(
                case_id=case_id,
                model_id=model_id,
                target_class=target_class,
                hm_path=hm_path,
                t1c_path=t1c_path,
                iso_result=iso,
                align_result=align,
                out_png=png_path,
            )
            generated_figures.append(str(png_path))

        # Store compact summary (strip raw vertex/face coordinate arrays from benchmark JSON)
        compact_shells = [
            {
                "level": s["level"],
                "label": s["label"],
                "color": s["color"],
                "opacity_scale": s["opacity_scale"],
                "n_vertices": s["n_vertices"],
                "n_faces": s["n_faces"],
                "raw_faces": s["raw_faces"],
                "decimated": s["decimated"],
                "n_voxels_above": s["n_voxels_above"],
                "bounds": s["bounds"],
                "centroid_world_mm": s["centroid_world_mm"],
            }
            for s in iso["surfaces"]
        ]
        iso_summary = {k: v for k, v in iso.items() if k != "surfaces"}
        iso_summary["n_surfaces"] = len(compact_shells)
        iso_summary["shells"] = compact_shells

        records.append(
            {
                "model_id": model_id,
                "case_id": case_id,
                "target_class": target_class,
                "target_class_code": code,
                "target_layer": target_layer,
                "upstream_status": upstream_status,
                "option_a": iso_summary,
                "option_b_2x": vol_b2,
                "option_b_3x": vol_b3,
            }
        )
        alignment_records.append(
            {
                "model_id": model_id,
                "case_id": case_id,
                "target_class": target_class,
                "target_class_code": code,
                "target_layer": target_layer,
                "upstream_status": upstream_status,
                **align,
            }
        )

    # Threshold sweep check on 2 representative maps (ET & diffuse SNFH)
    sweep_thresholds = [0.15, 0.35, 0.55, 0.75, 0.85, 0.9999]
    threshold_sweep: List[Dict[str, Any]] = []
    for model_id, case_id, target_class in [
        ("attention_unet", "BraTS-GLI-02194-103", 3),
        ("nnunet", "BraTS-GLI-02194-103", 2),
    ]:
        hm_path, meta = _resolve_saved_heatmap_and_meta(model_id, case_id, target_class)
        layer = str(meta["target_layer_name"])
        for t in sweep_thresholds:
            # 0.9999 tests high-threshold sparse/empty behavior without violating (0, 1)
            res = extract_gradcam_3d_isosurfaces_v2(
                hm_path,
                threshold=t,
                target_class=target_class,
                model_id=model_id,
                target_layer=layer,
                status="ok",
                max_faces_per_shell=max_faces_per_shell,
            )
            threshold_sweep.append(
                {
                    "model_id": model_id,
                    "case_id": case_id,
                    "target_class": target_class,
                    "target_class_code": LABEL_DEFINITIONS_V2[target_class].code,
                    "threshold": t,
                    "status": res["status"],
                    "n_surfaces": len(res["surfaces"]),
                    "shell_levels": [s["level"] for s in res["surfaces"]],
                    "voxels_above_threshold": res["voxels_above_threshold"],
                    "total_faces": res["total_faces"],
                    "payload_kb": round(res["payload_bytes_estimate"] / 1024.0, 2),
                    "extraction_seconds": res["extraction_seconds"],
                }
            )

    comp_chart_path = out_dir / "option_a_vs_option_b_benchmark.png"
    _render_option_comparison_chart(records, comp_chart_path)
    generated_figures.append(str(comp_chart_path))

    # Aggregate statistics across present vs. absent maps
    present_recs = [r for r in records if r["upstream_status"] == "ok"]
    absent_recs = [r for r in records if r["upstream_status"] != "ok"]
    present_align = [a for a in alignment_records if a["upstream_status"] == "ok"]
    absent_align = [a for a in alignment_records if a["upstream_status"] != "ok"]

    opt_a_times = [r["option_a"]["extraction_seconds"] for r in present_recs]
    opt_a_bytes = [r["option_a"]["payload_bytes_estimate"] for r in present_recs]
    opt_b2_times = [r["option_b_2x"]["extraction_seconds"] for r in present_recs]
    opt_b2_bytes = [r["option_b_2x"]["payload_bytes_estimate"] for r in present_recs]
    opt_b3_times = [r["option_b_3x"]["extraction_seconds"] for r in present_recs]
    opt_b3_bytes = [r["option_b_3x"]["payload_bytes_estimate"] for r in present_recs]

    peak_errs = [a["max_2d_3d_peak_error_mm"] for a in present_align]
    outside_brain_total = sum(int(a["outside_brain_vertices"]) for a in present_align)
    outside_aabb_total = sum(int(a["vertices_outside_brain_aabb"]) for a in present_align)
    all_present_aligned = all(a["all_alignment_checks_passed"] for a in present_align)
    all_absent_suppressed = all(a["suppression_verified"] and a["n_surfaces"] == 0 for a in absent_align)

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "partition": "Fold 0 inner validation ONLY (outer test strictly locked)",
        "models_evaluated": sorted(SUPPORTED_GRADCAM_3D_MODELS_V2.keys()),
        "swin_unetr_status": "BLOCKED (NO-GO verdict unchanged)",
        "n_total_maps": len(records),
        "n_present_maps": len(present_recs),
        "n_absent_maps": len(absent_recs),
        "default_threshold": threshold,
        "max_faces_per_shell": max_faces_per_shell,
        "budgets": {
            "max_extraction_seconds": BUDGET_MAX_SECONDS,
            "max_payload_mb": BUDGET_MAX_PAYLOAD_MB,
            "max_peak_alignment_error_mm": BUDGET_MAX_PEAK_ERROR_MM,
        },
        "option_a_summary": {
            "median_seconds": round(float(np.median(opt_a_times)), 4),
            "max_seconds": round(float(np.max(opt_a_times)), 4),
            "median_payload_kb": round(float(np.median(opt_a_bytes)) / 1024.0, 2),
            "max_payload_kb": round(float(np.max(opt_a_bytes)) / 1024.0, 2),
            "max_payload_mb": round(float(np.max(opt_a_bytes)) / (1024.0 * 1024.0), 3),
            "all_within_time_budget": all(t <= BUDGET_MAX_SECONDS for t in opt_a_times),
            "all_within_payload_budget": all(b <= BUDGET_MAX_PAYLOAD_BYTES for b in opt_a_bytes),
        },
        "option_b_2x_summary": {
            "median_seconds": round(float(np.median(opt_b2_times)), 4),
            "max_seconds": round(float(np.max(opt_b2_times)), 4),
            "median_payload_kb": round(float(np.median(opt_b2_bytes)) / 1024.0, 2),
            "max_payload_kb": round(float(np.max(opt_b2_bytes)) / 1024.0, 2),
            "max_payload_mb": round(float(np.max(opt_b2_bytes)) / (1024.0 * 1024.0), 3),
            "n_over_payload_budget": int(sum(1 for b in opt_b2_bytes if b > BUDGET_MAX_PAYLOAD_BYTES)),
            "all_within_payload_budget": all(b <= BUDGET_MAX_PAYLOAD_BYTES for b in opt_b2_bytes),
        },
        "option_b_3x_summary": {
            "median_seconds": round(float(np.median(opt_b3_times)), 4),
            "max_seconds": round(float(np.max(opt_b3_times)), 4),
            "median_payload_kb": round(float(np.median(opt_b3_bytes)) / 1024.0, 2),
            "max_payload_kb": round(float(np.max(opt_b3_bytes)) / 1024.0, 2),
            "max_payload_mb": round(float(np.max(opt_b3_bytes)) / (1024.0 * 1024.0), 3),
            "n_over_payload_budget": int(sum(1 for b in opt_b3_bytes if b > BUDGET_MAX_PAYLOAD_BYTES)),
            "all_within_payload_budget": all(b <= BUDGET_MAX_PAYLOAD_BYTES for b in opt_b3_bytes),
        },
        "alignment_summary": {
            "max_2d_3d_peak_error_mm": round(float(np.max(peak_errs)), 6),
            "total_outside_brain_vertices": outside_brain_total,
            "total_vertices_outside_brain_aabb": outside_aabb_total,
            "all_present_maps_aligned": all_present_aligned,
            "all_absent_maps_suppressed": all_absent_suppressed,
        },
        "recommended_option": "Option A (Multi-level translucent scalar isosurfaces via Marching Cubes)",
        "verdict": (
            "CONDITIONAL GO"
            if (
                all(t <= BUDGET_MAX_SECONDS for t in opt_a_times)
                and all(b <= BUDGET_MAX_PAYLOAD_BYTES for b in opt_a_bytes)
                and all_present_aligned
                and all_absent_suppressed
            )
            else "NO-GO"
        ),
        "generated_figures": generated_figures,
    }

    benchmark_payload = {
        "summary": summary,
        "records": records,
        "threshold_sweep": threshold_sweep,
    }
    alignment_payload = {
        "summary": summary["alignment_summary"],
        "records": alignment_records,
    }

    (out_dir / "gradcam_3d_benchmark.json").write_text(
        json.dumps(benchmark_payload, indent=2), encoding="utf-8"
    )
    (out_dir / "alignment_verification.json").write_text(
        json.dumps(alignment_payload, indent=2), encoding="utf-8"
    )
    return benchmark_payload


if __name__ == "__main__":
    result = run_feasibility_benchmark()
    s = result["summary"]
    print(f"VERDICT: {s['verdict']} | Recommended: {s['recommended_option']}")
    print(f"Maps evaluated: {s['n_total_maps']} ({s['n_present_maps']} present, {s['n_absent_maps']} absent)")
    print(f"Option A: median {s['option_a_summary']['median_seconds']}s, max {s['option_a_summary']['max_seconds']}s | median {s['option_a_summary']['median_payload_kb']} KB, max {s['option_a_summary']['max_payload_kb']} KB ({s['option_a_summary']['max_payload_mb']} MB)")
    print(f"Option B (2x): median {s['option_b_2x_summary']['median_payload_kb']} KB, max {s['option_b_2x_summary']['max_payload_kb']} KB ({s['option_b_2x_summary']['max_payload_mb']} MB), over-budget={s['option_b_2x_summary']['n_over_payload_budget']}")
    print(f"Option B (3x): median {s['option_b_3x_summary']['median_payload_kb']} KB, max {s['option_b_3x_summary']['max_payload_kb']} KB ({s['option_b_3x_summary']['max_payload_mb']} MB), over-budget={s['option_b_3x_summary']['n_over_payload_budget']}")
    print(f"Alignment: max 2D/3D peak err={s['alignment_summary']['max_2d_3d_peak_error_mm']} mm | outside_brain_vertices={s['alignment_summary']['total_outside_brain_vertices']} | outside_aabb={s['alignment_summary']['total_vertices_outside_brain_aabb']} | present_ok={s['alignment_summary']['all_present_maps_aligned']} | absent_suppressed={s['alignment_summary']['all_absent_maps_suppressed']}")
