"""
CranioVision Milestone 2B.1 — Visual evidence for v2 preprocessing and
native-space restoration.

Figures (written under ``outputs/audit/milestone2b1/figures/``):
  - ``preprocessing_audit_summary_v2.png``: crop/pad geometry, per-class
    annotated-voxel retention, annotation-to-crop-boundary distances, and
    per-check pass counts (all values read from the generated audit tables).
  - ``roundtrip_<case_id>.png``: tri-planar panels for the native input,
    the preprocessed grid, and the label restored to native space.

All overlays show REFERENCE ANNOTATIONS (``*-seg.nii``) passed through the
preprocess -> restore path. No model predictions are shown.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from ..config import RAW_DATA_DIR
from ..data.preprocessing_v2 import (
    DEFAULT_PREPROCESS_CONFIG_V2,
    LABEL_DTYPE_V2,
    PreprocessConfigV2,
    apply_record_orientation,
    load_case_v2,
    oriented_to_preprocessed_index,
    preprocess_loaded_case,
    resolve_case_paths_v2,
    restore_to_native,
)
from .dataset_audit_viz import (
    BRATS_LABELS,
    _add_orientation_labels,
    _compose_5class_overlay,
    _draw_contours,
    _window_mri_volume,
    select_focus_slice_coords,
)
from .preprocessing_v2_audit import CHECK_COLUMNS, CHECK_DESCRIPTIONS, DEFAULT_OUT_DIR, LABEL_CODES

BG_COLOR = "#0F172A"
CROP_COLOR = "#22D3EE"
PAD_COLOR = "#F472B6"


def _window_zscored(vol: np.ndarray, mask: np.ndarray) -> np.ndarray:
    vals = vol[mask]
    if vals.size == 0:
        return np.zeros_like(vol, dtype=np.float32)
    lo, hi = np.percentile(vals, 1.0), np.percentile(vals, 99.5)
    if hi <= lo:
        hi = lo + 1.0
    out = np.clip((vol - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
    out[~mask] = 0.0
    return out


def _slice_views(vol: np.ndarray, xyz: Sequence[int]) -> List[np.ndarray]:
    x, y, z = (int(v) for v in xyz)
    return [vol[:, :, z].T, vol[:, y, :].T, vol[x, :, :].T]


VIEW_NAMES = ("Axial", "Coronal", "Sagittal")
VIEW_ORIENT = (("A", "P", "L", "R"), ("S", "I", "L", "R"), ("S", "I", "P", "A"))
# For each view: which 3D axes map to (horizontal, vertical)
VIEW_AXES = ((0, 1), (0, 2), (1, 2))


def _draw_rect(ax, start: Sequence[int], end: Sequence[int], view: int, color: str, ls: str = "--", lw: float = 1.3) -> None:
    h_ax, v_ax = VIEW_AXES[view]
    ax.add_patch(
        mpatches.Rectangle(
            (start[h_ax] - 0.5, start[v_ax] - 0.5),
            end[h_ax] - start[h_ax],
            end[v_ax] - start[v_ax],
            fill=False, edgecolor=color, linestyle=ls, linewidth=lw,
        )
    )


def _overlay_padding(ax, shape3: Sequence[int], start: Sequence[int], end: Sequence[int], view: int) -> None:
    h_ax, v_ax = VIEW_AXES[view]
    H, V = shape3[h_ax], shape3[v_ax]
    rgba = np.zeros((V, H, 4), dtype=np.float32)
    pad = np.ones((V, H), dtype=bool)
    pad[start[v_ax]:end[v_ax], start[h_ax]:end[h_ax]] = False
    r, g, b = matplotlib.colors.to_rgb(PAD_COLOR)
    rgba[pad] = (r, g, b, 0.28)
    ax.imshow(rgba, origin="lower", interpolation="nearest")


def render_preprocessing_roundtrip_figure(
    case_id: str,
    data_dir: Path,
    output_path: Path,
    *,
    config: PreprocessConfigV2 = DEFAULT_PREPROCESS_CONFIG_V2,
    role: str = "",
) -> Dict[str, Any]:
    """Native input vs. preprocessed grid vs. restored native label (reference annotation only)."""
    paths = resolve_case_paths_v2(Path(data_dir) / case_id, case_id, require_label=True)
    loaded = load_case_v2(paths, case_id=case_id, include_label=True, modality_order=config.modality_order)
    res = preprocess_loaded_case(loaded, include_label=True, config=config)
    rec = res.record
    ip = rec["image_pipeline"]
    t1c_idx = list(config.modality_order).index("t1c")

    raw_lbl = np.rint(loaded.label).astype(LABEL_DTYPE_V2)
    restored = restore_to_native(res.label, rec, is_label=True)[0]
    mismatch = int(np.count_nonzero(restored != raw_lbl))

    t1c_ras = _window_mri_volume(apply_record_orientation(loaded.images[t1c_idx], rec))
    seg_ras = apply_record_orientation(raw_lbl, rec)
    restored_ras = apply_record_orientation(restored, rec)
    pp_t1c = _window_zscored(res.image[t1c_idx], res.foreground_mask)
    pp_seg = res.label[0]

    xyz_ras = select_focus_slice_coords(seg_ras, focus_label=None)
    if ip["spacing"]["resampled"]:
        sc = ip["spacing"]["scale_input_per_output_voxel"]
        xyz_or = tuple(int(round((i + 0.5) / s - 0.5)) for i, s in zip(xyz_ras, sc))
    else:
        xyz_or = tuple(int(i) for i in xyz_ras)
    xyz_pp = oriented_to_preprocessed_index(xyz_or, rec)

    bb_s = ip["foreground_crop"]["bbox_start"]
    bb_e = ip["foreground_crop"]["bbox_end_exclusive"]
    pb = ip["padding"]["pad_before"]
    cs = ip["foreground_crop"]["crop_shape"]
    pp_crop_s = list(pb)
    pp_crop_e = [p + c for p, c in zip(pb, cs)]
    final_shape = ip["padding"]["final_shape"]

    fig, axes = plt.subplots(3, 3, figsize=(15.5, 16.6), dpi=170, facecolor=BG_COLOR)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.870, bottom=0.072, wspace=0.06, hspace=0.31)

    rows = [
        ("A. Native input (displayed in RAS)", t1c_ras, seg_ras, xyz_ras),
        ("B. Preprocessed v2 grid (z-scored T1c)", pp_t1c, pp_seg, xyz_pp),
        ("C. Restored to native grid (displayed in RAS)", t1c_ras, restored_ras, xyz_ras),
    ]
    for r, (row_title, bg, seg, xyz) in enumerate(rows):
        bg_views = _slice_views(bg, xyz)
        seg_views = _slice_views(seg, xyz)
        for v in range(3):
            ax = axes[r, v]
            ax.set_facecolor("#000000")
            ax.imshow(_compose_5class_overlay(bg_views[v], seg_views[v], alpha=0.48), origin="lower", interpolation="nearest")
            _draw_contours(ax, seg_views[v], linewidth=0.8)
            if r == 0:
                _draw_rect(ax, bb_s, bb_e, v, CROP_COLOR)
            elif r == 1:
                _overlay_padding(ax, final_shape, pp_crop_s, pp_crop_e, v)
                _draw_rect(ax, pp_crop_s, pp_crop_e, v, CROP_COLOR)
            _add_orientation_labels(ax, *VIEW_ORIENT[v])
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#334155")
            ax.set_title(f"{VIEW_NAMES[v]}", color="#E2E8F0", fontsize=10, fontweight="bold", pad=4)

        if r == 0:
            info = (f"{row_title} | native {ip['native']['axcodes']} {'x'.join(map(str, ip['native']['shape']))}, "
                    f"{'x'.join(f'{z:g}' for z in ip['native']['zooms_mm'])} mm | slice RAS {list(xyz_ras)} | "
                    f"cyan dashed = image-derived foreground crop")
        elif r == 1:
            info = (f"{row_title} | crop {'x'.join(map(str, cs))} -> padded {'x'.join(map(str, final_shape))} "
                    f"(pad before {pb}, after {ip['padding']['pad_after']}) | pink = padding | slice {list(xyz_pp)}")
        else:
            info = (f"{row_title} | shape {'x'.join(map(str, restored.shape))}, original affine & {ip['native']['axcodes']} "
                    f"orientation | voxel mismatch vs raw label = {mismatch:,}")
        fig.text(0.5, axes[r, 0].get_position().y1 + 0.022, info, ha="center", va="bottom",
                 color="#F8FAFC", fontsize=9.5, fontweight="bold")

    lp = rec["label_pipeline"]
    counts = ", ".join(f"{k} {lp['counts_native'][k]:,}->{lp['counts_preprocessed'][k]:,}" for k in LABEL_CODES)
    fig.text(0.5, 0.980, f"[REFERENCE ANNOTATION ROUND-TRIP — NOT A MODEL PREDICTION]  {case_id}"
             + (f"  |  {role}" if role else ""),
             ha="center", va="top", color="#FFFFFF", fontsize=12.2, fontweight="bold")
    fig.text(0.5, 0.958,
             f"{rec['preprocessing_version']}: channels {ip['modality_order']} | RAS | resampled={ip['spacing']['resampled']} | "
             f"crop from MRI foreground only (segmentation never used)",
             ha="center", va="top", color="#CBD5E1", fontsize=9.1)
    fig.text(0.5, 0.940,
             f"Reference-label voxels (raw -> preprocessed): {counts}",
             ha="center", va="top", color="#CBD5E1", fontsize=9.1)
    fig.text(0.5, 0.922,
             "Row C shows the reference annotation after preprocess -> restore; the same path will place future model "
             "predictions back onto the input NIfTI grid.",
             ha="center", va="top", color="#94A3B8", fontsize=8.8, style="italic")

    handles = [
        mpatches.Patch(facecolor=BRATS_LABELS[i]["hex"], edgecolor="#FFFFFF", label=BRATS_LABELS[i]["short"])
        for i in (1, 2, 3, 4)
    ] + [
        mpatches.Patch(facecolor="none", edgecolor=CROP_COLOR, linestyle="--", label="Image-derived foreground crop"),
        mpatches.Patch(facecolor=PAD_COLOR, alpha=0.4, edgecolor="none", label="Constant padding (0)"),
    ]
    leg = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.012), ncol=6,
                     frameon=True, facecolor="#1E293B", edgecolor="#475569", fontsize=9.2)
    for t in leg.get_texts():
        t.set_color("#F8FAFC")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=170, facecolor=BG_COLOR)
    plt.close(fig)
    return {
        "case_id": case_id,
        "role": role,
        "output_path": str(output_path),
        "slice_ras": [int(v) for v in xyz_ras],
        "slice_preprocessed": [int(v) for v in xyz_pp],
        "restored_mismatch_voxels": mismatch,
        "crop_shape": list(cs),
        "final_shape": list(final_shape),
        "counts_native": lp["counts_native"],
        "counts_preprocessed": lp["counts_preprocessed"],
    }


def _read_case_csv(path: Path) -> List[Dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def plot_preprocessing_audit_summary(
    case_csv: Path,
    summary_json: Path,
    output_path: Path,
) -> Dict[str, Any]:
    rows = _read_case_csv(case_csv)
    summary = json.loads(Path(summary_json).read_text(encoding="utf-8"))
    ok = [r for r in rows if not r.get("error")]
    n = len(rows)

    plt.rcParams.update({"font.size": 9.5})
    fig, axs = plt.subplots(2, 2, figsize=(15.5, 11.0), dpi=170)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.88, bottom=0.07, wspace=0.42, hspace=0.38)

    # A. Crop dimensions per axis with padded targets
    ax = axs[0, 0]
    rng = np.random.default_rng(0)
    pad_vals: Dict[str, List[int]] = {"x": [], "y": [], "z": []}
    for r in ok:
        for a, v in zip("xyz", r["final_shape"].split("x")):
            pad_vals[a].append(int(v))
    all_mins = []
    all_maxs = []
    for i, a in enumerate("xyz"):
        vals = np.array([int(r[f"crop_{a}"]) for r in ok])
        all_mins.append(int(vals.min()))
        all_maxs.append(max(int(vals.max()), max(pad_vals[a])))
        ax.scatter(i + rng.uniform(-0.14, 0.14, vals.size), vals, s=10, alpha=0.6, color="#2563EB",
                   label="Foreground crop size" if i == 0 else None)
        for pv in sorted(set(pad_vals[a])):
            cnt = pad_vals[a].count(pv)
            ax.hlines(pv, i - 0.25, i + 0.25, colors="#DB2777", linewidth=2.0,
                      label="Padded size (multiple of 32)" if (i == 0 and pv == min(pad_vals[a])) else None)
            ax.text(i + 0.27, pv, f"{pv} (n={cnt})", va="center", fontsize=7.8, color="#9D174D")
        ax.text(i, vals.min() - 3.0, f"{vals.min()}–{vals.max()}", ha="center", va="top", fontsize=8.2, color="#1E3A8A")
    ax.set_xticks(range(3))
    ax.set_xticklabels(["X (R–L)", "Y (A–P)", "Z (S–I)"])
    ax.set_xlim(-0.50, 3.10)
    ax.set_ylim(min(all_mins) - 13, max(all_maxs) + 8)
    ax.set_ylabel("Voxels (1 mm)")
    ax.set_title(f"A. Image-derived foreground crop vs. padded grid (n={len(ok)})", fontweight="bold")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(axis="y", alpha=0.35, linestyle="--")

    # B. Per-class annotated voxels retained
    ax = axs[0, 1]
    tot = summary["label_voxel_totals"]
    x = np.arange(len(LABEL_CODES))
    raw = [tot[c]["raw"] for c in LABEL_CODES]
    pp = [tot[c]["preprocessed"] for c in LABEL_CODES]
    lost = [tot[c]["lost"] for c in LABEL_CODES]
    colors = [BRATS_LABELS[i]["hex"] for i in (1, 2, 3, 4)]
    ax.bar(x - 0.2, raw, width=0.38, color=colors, edgecolor="#0F172A", label="Native raw")
    ax.bar(x + 0.2, pp, width=0.38, color=colors, edgecolor="#0F172A", hatch="//", alpha=0.75, label="After v2 crop + pad")
    for i in range(len(LABEL_CODES)):
        ax.text(x[i], max(raw[i], pp[i]) * 1.02, f"{raw[i]:,}\n→ {pp[i]:,}\nlost {lost[i]}", ha="center",
                va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c} ({i})" for i, c in zip((1, 2, 3, 4), LABEL_CODES)])
    ax.set_ylim(0, max(raw) * 1.35)
    ax.set_ylabel("Annotated voxels, all scans")
    ax.set_title("B. Reference-annotation voxels retained per class", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.35, linestyle="--")

    # C. Distance from annotation to crop boundary
    ax = axs[1, 0]
    d = np.array([int(r["min_label_to_crop_boundary_vox"]) for r in ok if r.get("min_label_to_crop_boundary_vox") not in ("", None)])
    bins = np.arange(0, max(d.max() + 2, 5), 1) if d.size else np.arange(0, 5)
    ax.hist(d, bins=bins, color="#0EA5E9", edgecolor="#0C4A6E")
    md = summary["min_label_to_crop_boundary_vox"]
    ax.set_xlabel("Minimum distance from any annotated voxel to crop boundary (voxels)")
    ax.set_ylabel("Scans")
    ax.set_title(f"C. Annotation-to-crop-boundary distance (min={md.get('min')}, median={md.get('median')}, "
                 f"touching={md.get('n_cases_touching_crop_boundary')})", fontweight="bold", fontsize=9.6)
    ax.grid(axis="y", alpha=0.35, linestyle="--")

    # D. Check pass counts
    ax = axs[1, 1]
    passes = [summary["check_pass_counts"][c] for c in CHECK_COLUMNS]
    y = np.arange(len(CHECK_COLUMNS))[::-1]
    bar_cols = ["#16A34A" if p == n else "#DC2626" for p in passes]
    ax.barh(y, passes, color=bar_cols)
    for yi, p in zip(y, passes):
        ax.text(p + n * 0.01, yi, f"{p}/{n}", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels([c.replace("check_", "").replace("_", " ") for c in CHECK_COLUMNS], fontsize=8.2)
    ax.set_xlim(0, n * 1.15 if n else 1)
    ax.set_xlabel("Scans passing")
    ax.set_title(f"D. Per-check pass counts ({summary['n_cases_all_checks_passed']}/{n} scans pass all)", fontweight="bold")

    status = summary["audit_status"]
    fig.suptitle(
        f"Milestone 2B.1 — v2 Preprocessing & Native-Space Restoration Audit ({summary['preprocessing_version']}) | "
        f"status ok={status['ok']}",
        fontsize=13, fontweight="bold", y=0.975,
    )
    fig.text(0.5, 0.925,
             f"Reference annotations only (no model predictions) | resampled scans: {summary['n_cases_resampled']} | "
             f"native orientation: {summary['native_axcodes_counts']} | spacing: {summary['native_zooms_counts']} | "
             f"manifest {summary['manifest_id']}",
             ha="center", fontsize=9.2, color="#334155")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=170)
    plt.close(fig)
    return {
        "output_path": str(output_path),
        "n_cases": n,
        "check_pass_counts": dict(zip(CHECK_COLUMNS, passes)),
        "label_voxel_totals": tot,
        "min_label_to_crop_boundary_vox": md,
    }


def run_preprocessing_v2_figures(
    audit_dir: Path = DEFAULT_OUT_DIR,
    data_dir: Path = RAW_DATA_DIR,
) -> List[str]:
    audit_dir = Path(audit_dir)
    fig_dir = audit_dir / "figures"
    summary_path = audit_dir / "preprocessing_audit_summary_v2.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    out: List[str] = []
    meta = plot_preprocessing_audit_summary(
        audit_dir / "preprocessing_case_audit_v2.csv", summary_path, fig_dir / "preprocessing_audit_summary_v2.png"
    )
    out.append(meta["output_path"])
    rt_meta = []
    for ex in summary["roundtrip_examples"]["examples"]:
        m = render_preprocessing_roundtrip_figure(
            ex["case_id"], data_dir, fig_dir / f"roundtrip_{ex['case_id']}.png", role=ex["role"]
        )
        rt_meta.append(m)
        out.append(m["output_path"])
    (fig_dir / "figures_manifest_v2.json").write_text(
        json.dumps({"summary_figure": meta, "roundtrip_figures": rt_meta}, indent=2), encoding="utf-8"
    )
    return out
