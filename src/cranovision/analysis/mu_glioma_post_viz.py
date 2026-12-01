"""
CranioVision — MU-Glioma-Post Audit Visualizations & Selectable Case Inspector.

Strictly separated from expensive full-volume NIfTI auditing:
  - Summary charts read ONLY the cached ``mu_glioma_audit_summary.json`` payload
    (zero full-dataset NIfTI reads for cosmetic figure updates).
  - Triplanar overlays read ONLY the deterministically selected showcase cases
    or the single case requested via ``inspect_mu_glioma_case(...)``.
  - Reuses CranioVision's colorblind-safe 5-class palette and overlay primitives
    from ``dataset_audit_viz.py``, clearly labeling every MRI overlay as
    **REFERENCE ANNOTATION (NOT MODEL PREDICTION)**.
"""
from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from .dataset_audit_viz import (
    BRATS_LABELS,
    COMPOSITE_COLORS,
    _compose_5class_overlay,
    _draw_contours,
    _window_mri_volume,
    select_focus_slice_coords,
)
from .mu_glioma_post_audit import FOREGROUND_LABELS, LABEL_CODES, MRI_MODALITIES


# ══════════════════════════════════════════════════════════════════════════════
# 1. PATIENT / VISIT DISTRIBUTION CHART
# ══════════════════════════════════════════════════════════════════════════════


def plot_mu_patient_visit_distribution(
    audit_summary: Mapping[str, Any],
    *,
    output_path: Path,
) -> str:
    """Render 2-panel longitudinal patient/visit distribution chart vs published counts."""
    inv = audit_summary["inventory_summary"]
    pvc = inv["patient_visit_counts"]
    counts = sorted(pvc.values())
    freq = Counter(counts)
    xs = sorted(freq.keys())
    ys = [freq[k] for k in xs]

    pub = inv["published_comparison"]
    n_p = pub["observed_patients"]
    n_tp = pub["observed_timepoints"]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=160, facecolor="#0F172A")
    fig.subplots_adjust(left=0.065, right=0.97, top=0.80, bottom=0.15, wspace=0.22)

    # Panel A: Patients by visit count
    ax = axes[0]
    ax.set_facecolor("#1E293B")
    bars = ax.bar(xs, ys, color="#38BDF8", edgecolor="#0284C7", linewidth=1.0, width=0.68)
    for b, v in zip(bars, ys):
        ax.text(b.get_x() + b.get_width() / 2.0, v + max(ys) * 0.02, str(v), ha="center", va="bottom", color="#F8FAFC", fontsize=8.4, fontweight="bold")
    ax.set_xlabel("Timepoint_* Visits per PatientID_*", color="#CBD5E1", fontsize=9.0)
    ax.set_ylabel("Number of Patients", color="#CBD5E1", fontsize=9.0)
    ax.set_title("A. Longitudinal Visit-Count Distribution", color="#F8FAFC", fontsize=10.2, fontweight="bold", pad=8)
    ax.set_xticks(xs)
    ax.set_ylim(0, max(ys) * 1.18 if ys else 1)
    ax.tick_params(colors="#CBD5E1", labelsize=8.4)
    ax.grid(True, axis="y", color="#334155", alpha=0.55)
    for sp in ax.spines.values():
        sp.set_edgecolor("#475569")

    # Panel B: Cumulative timepoints contributed by multi-visit patients + published comparison
    ax2 = axes[1]
    ax2.set_facecolor("#1E293B")
    scans_per_bucket = [k * freq[k] for k in xs]
    bars2 = ax2.bar(xs, scans_per_bucket, color="#A855F7", edgecolor="#6B21A8", linewidth=1.0, width=0.68)
    for b, v in zip(bars2, scans_per_bucket):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + max(scans_per_bucket) * 0.02, str(v), ha="center", va="bottom", color="#F8FAFC", fontsize=8.4, fontweight="bold")
    ax2.set_xlabel("Timepoint_* Visits per PatientID_*", color="#CBD5E1", fontsize=9.0)
    ax2.set_ylabel("Total Timepoints Contributed", color="#CBD5E1", fontsize=9.0)
    ax2.set_title("B. Total Scans by Patient Longitudinal Depth", color="#F8FAFC", fontsize=10.2, fontweight="bold", pad=8)
    ax2.set_xticks(xs)
    ax2.set_ylim(0, max(scans_per_bucket) * 1.24 if scans_per_bucket else 1)
    ax2.tick_params(colors="#CBD5E1", labelsize=8.4)
    ax2.grid(True, axis="y", color="#334155", alpha=0.55)
    for sp in ax2.spines.values():
        sp.set_edgecolor("#475569")

    n_multi = sum(1 for v in counts if v >= 2)
    med_v = float(np.median(counts)) if counts else 0.0
    box_txt = (
        f"Observed : {n_p} patients / {n_tp} timepoints\n"
        f"Published: {pub['published_patients']} patients / {pub['published_timepoints']} timepoints\n"
        f"Multi-visit (>=2): {n_multi}/{n_p} ({100.0 * n_multi / max(1, n_p):.1f}%)\n"
        f"Median visits/pt : {med_v:.1f} (max={max(counts) if counts else 0})"
    )
    ax2.text(
        0.97,
        0.95,
        box_txt,
        transform=ax2.transAxes,
        ha="right",
        va="top",
        multialignment="left",
        fontsize=8.0,
        family="DejaVu Sans Mono",
        color="#F8FAFC",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#0F172A", edgecolor="#475569", linewidth=0.9),
    )

    fig.text(
        0.5,
        0.955,
        "MU-Glioma-Post Mirror — Patient & Longitudinal Timepoint Structure",
        ha="center",
        va="top",
        color="#FFFFFF",
        fontsize=12.0,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.895,
        "Patient-grouped splitting is mandatory: longitudinal Timepoint_* scans of each PatientID_* must never cross splits.",
        ha="center",
        va="top",
        color="#CBD5E1",
        fontsize=8.7,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, facecolor="#0F172A")
    plt.close(fig)
    return str(output_path)


# ══════════════════════════════════════════════════════════════════════════════
# 2. CLASS PREVALENCE & NONZERO VOLUME DISTRIBUTIONS
# ══════════════════════════════════════════════════════════════════════════════


def plot_mu_class_prevalence_and_volumes(
    audit_summary: Mapping[str, Any],
    *,
    output_path: Path,
) -> str:
    """Render 2-panel class prevalence and log-scale volume distribution chart."""
    records = [r for r in audit_summary["case_records"] if r["seg_stats"].get("readable")]
    n_seg = max(1, len(records))

    codes = ["NETC", "SNFH", "ET", "RC"]
    colors = [BRATS_LABELS[i]["hex"] for i in (1, 2, 3, 4)]
    prev_pcts = []
    present_counts = []
    vol_lists: List[List[float]] = []

    for c in codes:
        vols = [
            float(r["seg_stats"]["per_label"][c]["volume_cm3"])
            for r in records
            if r["seg_stats"].get("per_label", {}).get(c, {}).get("present")
        ]
        present_counts.append(len(vols))
        prev_pcts.append(100.0 * len(vols) / n_seg)
        vol_lists.append(vols)

    # Also compute TC & WT composites for Panel B
    tc_vols = [float(r["seg_stats"]["composites"]["TC"]["volume_cm3"]) for r in records if r["seg_stats"]["composites"]["TC"]["voxels"] > 0]
    wt_vols = [float(r["seg_stats"]["composites"]["WT"]["volume_cm3"]) for r in records if r["seg_stats"]["composites"]["WT"]["voxels"] > 0]

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.6), dpi=160, facecolor="#0F172A")
    fig.subplots_adjust(left=0.06, right=0.97, top=0.80, bottom=0.16, wspace=0.22)

    # Panel A: Prevalence
    ax = axes[0]
    ax.set_facecolor("#1E293B")
    x = np.arange(len(codes))
    bars = ax.bar(x, prev_pcts, color=colors, edgecolor="#F8FAFC", linewidth=0.8, width=0.58)
    for b, pct, cnt in zip(bars, prev_pcts, present_counts):
        ax.text(b.get_x() + b.get_width() / 2.0, pct + 2.0, f"{pct:.1f}%\n({cnt}/{n_seg})", ha="center", va="bottom", color="#F8FAFC", fontsize=8.1, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([BRATS_LABELS[i]["short"] for i in (1, 2, 3, 4)], color="#CBD5E1", fontsize=8.8)
    ax.set_ylabel("Prevalence Across Readable Masks (%)", color="#CBD5E1", fontsize=9.0)
    ax.set_ylim(0, 118)
    ax.set_title("A. Reference Label Prevalence (0=BG Excluded)", color="#F8FAFC", fontsize=10.2, fontweight="bold", pad=8)
    ax.tick_params(colors="#CBD5E1", labelsize=8.4)
    ax.grid(True, axis="y", color="#334155", alpha=0.55)
    for sp in ax.spines.values():
        sp.set_edgecolor("#475569")

    # Panel B: Log-scale nonzero volumes (cm^3)
    ax2 = axes[1]
    ax2.set_facecolor("#1E293B")
    all_labels = ["1: NETC", "2: SNFH", "3: ET", "4: RC", "TC\n(1+3)", "WT\n(1+2+3)"]
    all_data = vol_lists + [tc_vols, wt_vols]
    all_colors = colors + [COMPOSITE_COLORS["TC"]["hex"], COMPOSITE_COLORS["WT"]["hex"]]

    positions = []
    plot_data = []
    plot_cols = []
    for i, (d, col) in enumerate(zip(all_data, all_colors)):
        if d:
            positions.append(i)
            plot_data.append(d)
            plot_cols.append(col)

    if plot_data:
        bp = ax2.boxplot(
            plot_data,
            positions=positions,
            widths=0.52,
            patch_artist=True,
            showfliers=True,
            flierprops=dict(marker="o", markersize=3.0, markerfacecolor="#94A3B8", markeredgecolor="none", alpha=0.55),
            medianprops=dict(color="#0F172A", linewidth=1.8),
            whiskerprops=dict(color="#CBD5E1", linewidth=1.0),
            capprops=dict(color="#CBD5E1", linewidth=1.0),
        )
        for patch, col in zip(bp["boxes"], plot_cols):
            patch.set_facecolor(col)
            patch.set_alpha(0.85)
            patch.set_edgecolor("#F8FAFC")
        for pos, d in zip(positions, plot_data):
            med = float(np.median(d))
            ax2.text(pos, max(d) * 1.22, f"med\n{med:.2f}", ha="center", va="bottom", color="#E2E8F0", fontsize=7.3)
        ax2.set_yscale("log")
        ymax = max(max(d) for d in plot_data) * 3.5
        ymin = max(1e-4, min(min(d) for d in plot_data) * 0.5)
        ax2.set_ylim(ymin, ymax)

    ax2.set_xticks(range(len(all_labels)))
    ax2.set_xticklabels(all_labels, color="#CBD5E1", fontsize=8.3)
    ax2.set_ylabel("Nonzero Volume (cm³, log scale)", color="#CBD5E1", fontsize=9.0)
    ax2.set_title("B. Present-Only Volume Distributions (cm³)", color="#F8FAFC", fontsize=10.2, fontweight="bold", pad=8)
    ax2.tick_params(colors="#CBD5E1", labelsize=8.4)
    ax2.grid(True, axis="y", which="both", color="#334155", alpha=0.5)
    for sp in ax2.spines.values():
        sp.set_edgecolor("#475569")

    fig.text(
        0.5,
        0.955,
        "MU-Glioma-Post Mirror — Reference Label Prevalence & Volume Distributions",
        ha="center",
        va="top",
        color="#FFFFFF",
        fontsize=12.0,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.895,
        "Documented 5-label schema: 0=BG, 1=NETC, 2=SNFH, 3=ET, 4=RC (TC = NETC+ET; WT = NETC+SNFH+ET, excluding RC).",
        ha="center",
        va="top",
        color="#CBD5E1",
        fontsize=8.7,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, facecolor="#0F172A")
    plt.close(fig)
    return str(output_path)


# ══════════════════════════════════════════════════════════════════════════════
# 3. TINY REGIONS, DISCONNECTED COMPONENTS & OUTSIDE-MRI SUPPORT
# ══════════════════════════════════════════════════════════════════════════════


def plot_mu_tiny_regions_and_components(
    audit_summary: Mapping[str, Any],
    *,
    output_path: Path,
) -> str:
    """Render 2-panel tiny-region counts and disconnected component distributions."""
    agg = audit_summary["cohort_aggregates"]
    lsum = agg["label_integrity"]["per_label_summary"]
    osup = agg["outside_mri_support"]
    records = [r for r in audit_summary["case_records"] if r["seg_stats"].get("readable")]

    codes = ["NETC", "SNFH", "ET", "RC"]
    x = np.arange(len(codes))
    w = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.6), dpi=160, facecolor="#0F172A")
    fig.subplots_adjust(left=0.06, right=0.97, top=0.80, bottom=0.16, wspace=0.22)

    # Panel A: Tiny region counts
    ax = axes[0]
    ax.set_facecolor("#1E293B")
    t50 = [lsum[c]["tiny_lt50_scans"] for c in codes]
    t100 = [lsum[c]["tiny_lt100_scans"] for c in codes]
    t250 = [lsum[c]["tiny_lt250_scans"] for c in codes]
    b1 = ax.bar(x - w, t50, width=w, color="#F43F5E", label="< 50 voxels")
    b2 = ax.bar(x, t100, width=w, color="#F59E0B", label="< 100 voxels")
    b3 = ax.bar(x + w, t250, width=w, color="#38BDF8", label="< 250 voxels")
    ymax = max(t50 + t100 + t250 + [1])
    for bars in (b1, b2, b3):
        for b in bars:
            h = int(b.get_height())
            ax.text(b.get_x() + b.get_width() / 2.0, h + ymax * 0.02, str(h), ha="center", va="bottom", color="#F8FAFC", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([BRATS_LABELS[i]["short"] for i in (1, 2, 3, 4)], color="#CBD5E1", fontsize=8.8)
    ax.set_ylabel("Number of Present Scans", color="#CBD5E1", fontsize=9.0)
    ax.set_ylim(0, ymax * 1.42)
    ax.set_title("A. Tiny-Region Counts per Reference Class", color="#F8FAFC", fontsize=10.2, fontweight="bold", pad=8)
    leg_a = ax.legend(loc="upper center", ncol=3, frameon=True, facecolor="#0F172A", edgecolor="#475569", fontsize=8.0)
    for t in leg_a.get_texts():
        t.set_color("#F8FAFC")
    ax.tick_params(colors="#CBD5E1", labelsize=8.4)
    ax.grid(True, axis="y", color="#334155", alpha=0.55)
    for sp in ax.spines.values():
        sp.set_edgecolor("#475569")

    # Panel B: Disconnected 3D component counts (present scans)
    ax2 = axes[1]
    ax2.set_facecolor("#1E293B")
    comp_lists = [
        [int(r["seg_stats"]["per_label"][c]["n_components"]) for r in records if r["seg_stats"]["per_label"][c]["present"]]
        for c in codes
    ]
    pos = [i for i, d in enumerate(comp_lists) if d]
    pdata = [d for d in comp_lists if d]
    pcols = [BRATS_LABELS[i + 1]["hex"] for i in pos]
    if pdata:
        bp = ax2.boxplot(
            pdata,
            positions=pos,
            widths=0.50,
            patch_artist=True,
            flierprops=dict(marker="o", markersize=3.2, markerfacecolor="#CBD5E1", markeredgecolor="none", alpha=0.6),
            medianprops=dict(color="#0F172A", linewidth=1.8),
            whiskerprops=dict(color="#CBD5E1", linewidth=1.0),
            capprops=dict(color="#CBD5E1", linewidth=1.0),
        )
        for patch, col in zip(bp["boxes"], pcols):
            patch.set_facecolor(col)
            patch.set_alpha(0.85)
            patch.set_edgecolor("#F8FAFC")
        for p, d in zip(pos, pdata):
            ax2.text(p, max(d) + max(0.35, max(d) * 0.05), f"max={max(d)}", ha="center", va="bottom", color="#E2E8F0", fontsize=7.6)
        ax2.set_ylim(0, max(max(d) for d in pdata) * 1.55 + 1.5)

    ax2.set_xticks(x)
    ax2.set_xticklabels([BRATS_LABELS[i]["short"] for i in (1, 2, 3, 4)], color="#CBD5E1", fontsize=8.8)
    ax2.set_ylabel("3D Connected Components (26-conn)", color="#CBD5E1", fontsize=9.0)
    ax2.set_title("B. Lesion Fragmentation & Outside-MRI Annotation Check", color="#F8FAFC", fontsize=10.2, fontweight="bold", pad=8)
    ax2.tick_params(colors="#CBD5E1", labelsize=8.4)
    ax2.grid(True, axis="y", color="#334155", alpha=0.55)
    for sp in ax2.spines.values():
        sp.set_edgecolor("#475569")

    sup_txt = (
        f"Outside-MRI-Support Summary:\n"
        f"Cases w/ label outside MRI nonzero : {osup['n_cases_label_outside_mri_nonzero']}\n"
        f"Cases w/ label outside MRI bbox    : {osup['n_cases_label_outside_mri_bbox']}\n"
        f"BBox voxels lost : {osup['total_voxels_outside_mri_bbox_per_class']}"
    )
    ax2.text(
        0.97,
        0.96,
        sup_txt,
        transform=ax2.transAxes,
        ha="right",
        va="top",
        multialignment="left",
        fontsize=7.4,
        family="DejaVu Sans Mono",
        color="#F8FAFC",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#0F172A", edgecolor="#F59E0B" if osup["n_cases_label_outside_mri_bbox"] > 0 else "#475569", linewidth=0.9),
    )

    fig.text(
        0.5,
        0.955,
        "MU-Glioma-Post Mirror — Tiny Regions, Fragmentation & Outside-MRI Annotation Support",
        ha="center",
        va="top",
        color="#FFFFFF",
        fontsize=11.8,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.895,
        "Checks small-lesion sensitivity risk and verifies whether image-only foreground cropping could silently clip annotations.",
        ha="center",
        va="top",
        color="#CBD5E1",
        fontsize=8.7,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, facecolor="#0F172A")
    plt.close(fig)
    return str(output_path)


# ══════════════════════════════════════════════════════════════════════════════
# 4. GEOMETRY & INTENSITY OUTLIER DIAGNOSTICS
# ══════════════════════════════════════════════════════════════════════════════


def plot_mu_geometry_and_intensity_outliers(
    audit_summary: Mapping[str, Any],
    *,
    output_path: Path,
) -> str:
    """Render 2-panel geometry distribution and modality intensity-outlier chart."""
    agg = audit_summary["cohort_aggregates"]
    records = audit_summary["case_records"]
    shapes = agg["geometry_distributions"]["shapes"]
    ornts = agg["geometry_distributions"]["orientations_axcodes"]
    spacings = agg["geometry_distributions"]["spacings_mm"]

    fig, axes = plt.subplots(1, 2, figsize=(15.2, 5.6), dpi=160, facecolor="#0F172A")
    fig.subplots_adjust(left=0.06, right=0.97, top=0.80, bottom=0.18, wspace=0.22)

    # Panel A: Observed native shapes & geometry flags
    ax = axes[0]
    ax.set_facecolor("#1E293B")
    top_shapes = list(shapes.items())[:8]
    s_labels = [k for k, _ in top_shapes] or ["none"]
    s_vals = [v for _, v in top_shapes] or [0]
    sx = np.arange(len(s_labels))
    bars = ax.bar(sx, s_vals, color="#34D399", edgecolor="#059669", linewidth=1.0, width=0.55)
    for b, v in zip(bars, s_vals):
        ax.text(b.get_x() + b.get_width() / 2.0, v + max(s_vals) * 0.02 + 0.1, str(v), ha="center", va="bottom", color="#F8FAFC", fontsize=8.4, fontweight="bold")
    ax.set_xticks(sx)
    ax.set_xticklabels(s_labels, rotation=18, ha="right", color="#CBD5E1", fontsize=8.3)
    ax.set_ylabel("Number of Timepoints", color="#CBD5E1", fontsize=9.0)
    ax.set_ylim(0, max(s_vals) * 1.32 + 1)
    ax.set_title("A. Observed Native Shapes & Geometry Flags", color="#F8FAFC", fontsize=10.2, fontweight="bold", pad=8)
    ax.tick_params(colors="#CBD5E1", labelsize=8.4)
    ax.grid(True, axis="y", color="#334155", alpha=0.55)
    for sp in ax.spines.values():
        sp.set_edgecolor("#475569")

    geom_txt = (
        f"Orientations     : {dict(list(ornts.items())[:4])}\n"
        f"Spacings (mm)    : {dict(list(spacings.items())[:3])}\n"
        f"sform/qform diff : {agg['geometry_distributions']['n_sform_qform_mismatch_cases']} cases\n"
        f"Oblique affines  : {agg['geometry_distributions']['n_oblique_affine_cases']} cases\n"
        f"BraTS-2024 ref   : 182x218x182 (MNI, LAS)"
    )
    ax.text(
        0.97,
        0.96,
        geom_txt,
        transform=ax.transAxes,
        ha="right",
        va="top",
        multialignment="left",
        fontsize=7.6,
        family="DejaVu Sans Mono",
        color="#F8FAFC",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#0F172A", edgecolor="#475569", linewidth=0.9),
    )

    # Panel B: Max/p99.5 intensity tail ratios by modality
    ax2 = axes[1]
    ax2.set_facecolor("#1E293B")
    ratios_by_mod = [
        [
            float(r["modality_stats"][m]["max_to_p995_ratio"])
            for r in records
            if r["modality_stats"].get(m, {}).get("readable") and r["modality_stats"][m].get("max_to_p995_ratio") is not None
        ]
        for m in MRI_MODALITIES
    ]
    mpos = [i for i, d in enumerate(ratios_by_mod) if d]
    mdata = [d for d in ratios_by_mod if d]
    mcols = ["#38BDF8", "#F43F5E", "#A855F7", "#F59E0B"]
    if mdata:
        bp = ax2.boxplot(
            mdata,
            positions=mpos,
            widths=0.50,
            patch_artist=True,
            flierprops=dict(marker="o", markersize=3.2, markerfacecolor="#FB7185", markeredgecolor="none", alpha=0.65),
            medianprops=dict(color="#0F172A", linewidth=1.8),
            whiskerprops=dict(color="#CBD5E1", linewidth=1.0),
            capprops=dict(color="#CBD5E1", linewidth=1.0),
        )
        for patch, idx in zip(bp["boxes"], mpos):
            patch.set_facecolor(mcols[idx])
            patch.set_alpha(0.85)
            patch.set_edgecolor("#F8FAFC")
        ax2.axhline(10.0, color="#F43F5E", linestyle="--", linewidth=1.2, label="Outlier flag (max/p99.5 > 10)")
        ax2.set_yscale("log")
        ymax = max(15.0, max(max(d) for d in mdata) * 1.8)
        ax2.set_ylim(0.8, ymax)
        leg_b = ax2.legend(loc="upper right", frameon=True, facecolor="#0F172A", edgecolor="#475569", fontsize=8.0)
        for t in leg_b.get_texts():
            t.set_color("#F8FAFC")

    ax2.set_xticks(range(len(MRI_MODALITIES)))
    ax2.set_xticklabels([m.upper() for m in MRI_MODALITIES], color="#CBD5E1", fontsize=8.8)
    ax2.set_ylabel("Intensity Tail Ratio: max / p99.5 (log)", color="#CBD5E1", fontsize=9.0)
    ax2.set_title("B. MRI Intensity Spike / Tail Outliers by Modality", color="#F8FAFC", fontsize=10.2, fontweight="bold", pad=8)
    ax2.tick_params(colors="#CBD5E1", labelsize=8.4)
    ax2.grid(True, axis="y", which="both", color="#334155", alpha=0.5)
    for sp in ax2.spines.values():
        sp.set_edgecolor("#475569")

    fig.text(
        0.5,
        0.955,
        "MU-Glioma-Post Mirror — Geometry Distributions & Intensity Outlier Screening",
        ha="center",
        va="top",
        color="#FFFFFF",
        fontsize=11.8,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.895,
        "Identifies atlas/orientation shifts vs. BraTS-GLI 2024 and extreme intensity spikes that can affect z-score normalization.",
        ha="center",
        va="top",
        color="#CBD5E1",
        fontsize=8.7,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, facecolor="#0F172A")
    plt.close(fig)
    return str(output_path)


# ══════════════════════════════════════════════════════════════════════════════
# 5. DETERMINISTIC OVERLAY SELECTION & TRIPLANAR REFERENCE OVERLAYS
# ══════════════════════════════════════════════════════════════════════════════


def select_mu_glioma_overlay_examples(audit_summary: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """
    Deterministically select representative readable MU-Glioma-Post cases for
    triplanar reference annotation overlays (no cherry-picking):
      1. ``all_4_classes_median_netc``: median NETC volume among scans with all 4 classes present.
      2. ``tiny_netc_or_et``: smallest nonzero NETC (fallback: ET) lesion.
      3. ``largest_rc_no_netc``: largest resection cavity with NETC absent.
      4. ``outlier_or_outside_support``: worst outside-MRI-bbox/nonzero annotation case or
         geometry/intensity outlier (fallback: largest total WL volume).
      5. ``multi_component_lesion``: highest total foreground connected-component count.
    """
    candidates = [
        r
        for r in audit_summary["case_records"]
        if r["modality_stats"].get("t1c", {}).get("readable")
        and r["modality_stats"].get("t2f", {}).get("readable")
        and r["seg_stats"].get("readable")
        and r["alignment"]["all_shapes_match"]
    ]
    if not candidates:
        return []

    chosen_keys: set[str] = set()
    selections: List[Dict[str, Any]] = []

    def _add(cat: str, rec: Mapping[str, Any], focus_label: Optional[int], rule: str, summary: str) -> None:
        chosen_keys.add(rec["case_key"])
        selections.append(
            {
                "category": cat,
                "case_key": rec["case_key"],
                "patient_id": rec["patient_id"],
                "timepoint_id": rec["timepoint_id"],
                "focus_label": focus_label,
                "selection_rule": rule,
                "plain_language_summary": summary,
            }
        )

    # 1. All 4 classes present (median NETC volume)
    all4 = [
        r
        for r in candidates
        if all(r["seg_stats"]["per_label"][c]["present"] for c in ("NETC", "SNFH", "ET", "RC"))
    ]
    if all4:
        med_netc = float(np.median([r["seg_stats"]["per_label"]["NETC"]["voxels"] for r in all4]))
        ex1 = sorted(all4, key=lambda r: (abs(r["seg_stats"]["per_label"]["NETC"]["voxels"] - med_netc), r["case_key"]))[0]
        pl = ex1["seg_stats"]["per_label"]
        _add(
            "all_4_classes_median_netc",
            ex1,
            1,
            "Closest to median NETC voxel count among scans containing all four foreground labels (1,2,3,4).",
            f"All 4 reference classes present: NETC={pl['NETC']['voxels']:,}v, SNFH={pl['SNFH']['voxels']:,}v, ET={pl['ET']['voxels']:,}v, RC={pl['RC']['voxels']:,}v.",
        )

    # 2. Tiny NETC or ET lesion
    tiny_netc = [r for r in candidates if r["case_key"] not in chosen_keys and r["seg_stats"]["per_label"]["NETC"]["present"]]
    if tiny_netc:
        ex2 = sorted(tiny_netc, key=lambda r: (r["seg_stats"]["per_label"]["NETC"]["voxels"], r["case_key"]))[0]
        v = ex2["seg_stats"]["per_label"]["NETC"]["voxels"]
        _add(
            "tiny_netc_or_et",
            ex2,
            1,
            "Smallest nonzero NETC reference volume among remaining readable cases (tie-break: case_key).",
            f"Tiny NETC reference region ({v:,} voxels = {ex2['seg_stats']['per_label']['NETC']['volume_cm3']:.3f} cm³) illustrating small-lesion scale.",
        )
    else:
        tiny_et = [r for r in candidates if r["case_key"] not in chosen_keys and r["seg_stats"]["per_label"]["ET"]["present"]]
        if tiny_et:
            ex2 = sorted(tiny_et, key=lambda r: (r["seg_stats"]["per_label"]["ET"]["voxels"], r["case_key"]))[0]
            v = ex2["seg_stats"]["per_label"]["ET"]["voxels"]
            _add(
                "tiny_netc_or_et",
                ex2,
                3,
                "Smallest nonzero ET reference volume among remaining readable cases (fallback when no remaining NETC+).",
                f"Tiny ET reference region ({v:,} voxels = {ex2['seg_stats']['per_label']['ET']['volume_cm3']:.3f} cm³).",
            )

    # 3. Largest resection cavity with NETC absent
    rc_no_netc = [
        r
        for r in candidates
        if r["case_key"] not in chosen_keys
        and r["seg_stats"]["per_label"]["RC"]["present"]
        and not r["seg_stats"]["per_label"]["NETC"]["present"]
    ]
    if rc_no_netc:
        ex3 = sorted(rc_no_netc, key=lambda r: (-r["seg_stats"]["per_label"]["RC"]["voxels"], r["case_key"]))[0]
        v = ex3["seg_stats"]["per_label"]["RC"]["voxels"]
        _add(
            "largest_rc_no_netc",
            ex3,
            4,
            "Largest resection cavity (RC) reference volume among remaining NETC-absent scans.",
            f"Large post-operative resection cavity (RC={v:,} voxels, {ex3['seg_stats']['per_label']['RC']['volume_cm3']:.2f} cm³) with NETC absent.",
        )

    # 4. Outside-MRI-support / geometry-or-intensity outlier (fallback: largest WL)
    rem = [r for r in candidates if r["case_key"] not in chosen_keys]
    if rem:
        out_cases = [
            r
            for r in rem
            if r["seg_stats"].get("outside_mri_support", {}).get("label_voxels_outside_mri_bbox_total", 0) > 0
            or r["seg_stats"].get("outside_mri_support", {}).get("label_voxels_outside_mri_nonzero_total", 0) > 0
        ]
        if out_cases:
            ex4 = sorted(
                out_cases,
                key=lambda r: (
                    -r["seg_stats"]["outside_mri_support"].get("label_voxels_outside_mri_bbox_total", 0),
                    -r["seg_stats"]["outside_mri_support"].get("label_voxels_outside_mri_nonzero_total", 0),
                    r["case_key"],
                ),
            )[0]
            osup = ex4["seg_stats"]["outside_mri_support"]
            _add(
                "outlier_or_outside_support",
                ex4,
                None,
                "Highest count of reference label voxels outside MRI nonzero bounding box / nonzero support.",
                f"Annotation support flag: {osup['label_voxels_outside_mri_bbox_total']:,} voxels outside MRI bbox, {osup['label_voxels_outside_mri_nonzero_total']:,} outside MRI nonzero mask.",
            )
        else:
            flagged = [r for r in rem if len(r["issues"]) > 0]
            if flagged:
                ex4 = sorted(flagged, key=lambda r: (-len(r["issues"]), r["case_key"]))[0]
                _add(
                    "outlier_or_outside_support",
                    ex4,
                    None,
                    "Most audit flags among remaining readable cases (no outside-MRI-support cases found).",
                    f"Flagged case ({len(ex4['issues'])} flags): {', '.join(ex4['issues'][:4])}.",
                )
            else:
                ex4 = sorted(rem, key=lambda r: (-r["seg_stats"]["composites"]["WL"]["voxels"], r["case_key"]))[0]
                _add(
                    "outlier_or_outside_support",
                    ex4,
                    None,
                    "Largest total annotated lesion (WL) volume among remaining readable cases (zero outliers/support flags).",
                    f"Largest total reference lesion volume (WL={ex4['seg_stats']['composites']['WL']['volume_cm3']:.2f} cm³; zero geometry/support flags).",
                )

    # 5. Most fragmented / multi-component lesion
    rem2 = [r for r in candidates if r["case_key"] not in chosen_keys]
    if rem2:
        def _total_comp(r: Mapping[str, Any]) -> int:
            return sum(int(r["seg_stats"]["per_label"][c]["n_components"]) for c in ("NETC", "SNFH", "ET", "RC"))

        ex5 = sorted(rem2, key=lambda r: (-_total_comp(r), r["case_key"]))[0]
        tc = _total_comp(ex5)
        _add(
            "multi_component_lesion",
            ex5,
            None,
            "Highest total 3D disconnected-component count across foreground labels (1..4).",
            f"Multi-component reference mask ({tc} total 3D components across NETC/SNFH/ET/RC).",
        )

    return selections


def plot_mu_glioma_triplanar_reference_overlay(
    case_record: Mapping[str, Any],
    *,
    output_path: Path,
    category_label: str = "case_inspector",
    focus_label: Optional[int] = None,
    plain_language_note: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Render a matched 2-row native-space triplanar MRI overlay (T1c and T2-FLAIR)
    with clearly labeled REFERENCE ANNOTATIONS (not model predictions), consistent
    BraTS-GLI 2024 colors, orientation info, slice coordinates, and legend.
    """
    t1c_p = case_record["files"].get("t1c")
    t2f_p = case_record["files"].get("t2f")
    seg_p = case_record["files"].get("seg")
    if not (t1c_p and t2f_p and seg_p):
        raise ValueError(f"Case {case_record['case_key']} missing t1c, t2f, or seg path for overlay.")

    t1c = np.asarray(nib.load(t1c_p).dataobj, dtype=np.float32)
    t2f = np.asarray(nib.load(t2f_p).dataobj, dtype=np.float32)
    seg = np.rint(np.nan_to_num(np.asarray(nib.load(seg_p).dataobj, dtype=np.float64))).astype(np.int16)

    if focus_label is not None and np.any(seg == int(focus_label)):
        x, y, z = select_focus_slice_coords(seg, focus_label=int(focus_label))
        focus_desc = f"Ref class {focus_label} ({LABEL_CODES.get(int(focus_label), str(focus_label))})"
    else:
        x, y, z = select_focus_slice_coords(seg, focus_label=None)
        focus_desc = "Ref FG centroid"

    bg_t1c = _window_mri_volume(t1c)
    bg_t2f = _window_mri_volume(t2f)
    vnames = (f"Axial (z={z})", f"Coronal (y={y})", f"Sagittal (x={x})")

    def _views(vol: np.ndarray) -> List[np.ndarray]:
        return [vol[:, :, z].T, vol[:, y, :].T, vol[x, :, :].T]

    seg_views = _views(seg)
    rows = (
        ("ROW 1: T1c + REFERENCE ANNOTATION (Ground Truth Mask — Not Model Prediction)", _views(bg_t1c), "#38BDF8"),
        ("ROW 2: T2-FLAIR + REFERENCE ANNOTATION (Ground Truth Mask — Not Model Prediction)", _views(bg_t2f), "#F59E0B"),
    )

    fig, axes = plt.subplots(2, 3, figsize=(15.0, 10.6), dpi=160, facecolor="#0F172A")
    fig.subplots_adjust(left=0.035, right=0.965, top=0.835, bottom=0.115, wspace=0.06, hspace=0.28)

    for r_idx, (rlabel, bg_views, rcol) in enumerate(rows):
        for c_idx in range(3):
            ax = axes[r_idx, c_idx]
            ax.set_facecolor("#000000")
            ax.imshow(_compose_5class_overlay(bg_views[c_idx], seg_views[c_idx], alpha=0.46), origin="lower", interpolation="nearest")
            _draw_contours(ax, seg_views[c_idx], linewidth=0.9)
            ax.set_xticks([])
            ax.set_yticks([])
            for spn in ax.spines.values():
                spn.set_edgecolor("#475569")
                spn.set_linewidth(0.8)
            ax.set_title(vnames[c_idx], color="#E2E8F0", fontsize=9.2, fontweight="bold", pad=4)
        fig.text(0.50, axes[r_idx, 0].get_position().y1 + 0.020, rlabel, ha="center", va="bottom", color=rcol, fontsize=9.0, fontweight="bold")

    pg = case_record["primary_geometry"]
    sh = pg.get("shape") or list(t1c.shape)
    sp = pg.get("spacing_mm") or [1.0, 1.0, 1.0]
    axc = pg.get("axcodes") or "UNK"
    pl = case_record["seg_stats"].get("per_label", {})
    counts_str = " | ".join(f"{c}={pl.get(c, {}).get('voxels', 0):,}v" for c in ("NETC", "SNFH", "ET", "RC"))

    fig.text(
        0.50,
        0.975,
        f"MU-Glioma-Post REFERENCE ANNOTATION Overlay — {case_record['case_key']}",
        ha="center",
        va="top",
        color="#FFFFFF",
        fontsize=12.0,
        fontweight="bold",
    )
    fig.text(
        0.50,
        0.938,
        f"Category: [{category_label}] | Focus: {focus_desc} @ [x={x}, y={y}, z={z}] | Native {sh[0]}x{sh[1]}x{sh[2]} @ {sp[0]:.2f}x{sp[1]:.2f}x{sp[2]:.2f}mm ({axc})",
        ha="center",
        va="top",
        color="#CBD5E1",
        fontsize=8.6,
    )
    fig.text(
        0.50,
        0.905,
        f"Reference Voxels: {counts_str}" + (f" | {plain_language_note}" if plain_language_note else ""),
        ha="center",
        va="top",
        color="#94A3B8",
        fontsize=8.0,
    )

    handles = [mpatches.Patch(facecolor=BRATS_LABELS[i]["hex"], edgecolor="#FFFFFF", label=BRATS_LABELS[i]["full"]) for i in (1, 2, 3, 4)]
    leg = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.50, 0.015), ncol=2, frameon=True, facecolor="#1E293B", edgecolor="#475569", fontsize=8.3)
    for t in leg.get_texts():
        t.set_color("#F8FAFC")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, facecolor="#0F172A")
    plt.close(fig)

    return {
        "case_key": case_record["case_key"],
        "category": category_label,
        "slice_xyz": [int(x), int(y), int(z)],
        "focus_rule": focus_desc,
        "output_path": str(output_path),
    }


def inspect_mu_glioma_case(
    audit_summary: Mapping[str, Any],
    *,
    case_key: Optional[str] = None,
    output_dir: Path,
    focus_label: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Selectable case inspector: look up a case by ``case_key`` (e.g. ``PatientID_0003/Timepoint_1``)
    from cached audit records and render its on-demand triplanar reference overlay.
    """
    records = audit_summary["case_records"]
    if not records:
        raise ValueError("No audited case records available to inspect.")

    by_key = {r["case_key"]: r for r in records}
    if case_key is None:
        usable = [r for r in records if r["is_usable_case"]]
        rec = usable[0] if usable else records[0]
    else:
        if case_key not in by_key:
            sample = sorted(by_key.keys())[:10]
            raise KeyError(f"Case '{case_key}' not found. Sample available keys: {sample}")
        rec = by_key[case_key]

    safe_name = rec["case_key"].replace("/", "__").replace("\\", "__")
    out_p = Path(output_dir) / f"inspector_{safe_name}.png"
    overlay_meta = plot_mu_glioma_triplanar_reference_overlay(
        rec,
        output_path=out_p,
        category_label="selectable_case_inspector",
        focus_label=focus_label,
    )
    return {
        "case_key": rec["case_key"],
        "is_usable_case": rec["is_usable_case"],
        "primary_geometry": rec["primary_geometry"],
        "alignment": rec["alignment"],
        "issues": rec["issues"],
        "per_label": rec["seg_stats"].get("per_label", {}),
        "outside_mri_support": rec["seg_stats"].get("outside_mri_support", {}),
        "overlay": overlay_meta,
    }


__all__ = [
    "inspect_mu_glioma_case",
    "plot_mu_class_prevalence_and_volumes",
    "plot_mu_geometry_and_intensity_outliers",
    "plot_mu_glioma_triplanar_reference_overlay",
    "plot_mu_patient_visit_distribution",
    "plot_mu_tiny_regions_and_components",
    "select_mu_glioma_overlay_examples",
]
