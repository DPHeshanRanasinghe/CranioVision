"""
CranioVision v2 — Feature 2 Atlas & Registration Feasibility Benchmark.

Evaluates Identity, Rigid, Affine (masked), and Lesion/Cavity-Masked SyN registration
to matched `MNI152NLin6Asym` (1 mm LAS) across 6 representative Fold 0 inner-validation
cases (strictly 0 outer-test cases!), plus a masked vs. unmasked SyN ablation on the
two largest cavity/mass-effect scans, independent alignment QC metrics, Jacobian
diffeomorphic checks, discrete 5-label preservation, exploratory multi-compartment
Harvard-Oxford context, and crisp tri-planar visual overlay PNGs.

Usage:
    ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=4 OMP_NUM_THREADS=4 python -m src.cranovision.analysis.atlas_registration_feasibility_v2
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import ants
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from skimage.segmentation import find_boundaries

from ..atlas.registration_v2 import (
    ATLAS_PROVENANCE_V2,
    DEFAULT_CACHE_DIR,
    DEFAULT_FEASIBILITY_DIR,
    DEFAULT_SPLIT_MANIFEST,
    DEFAULT_TEMPLATE_DIR,
    HO_LEFT_SUBCORTICAL_IDS,
    HO_RIGHT_SUBCORTICAL_IDS,
    QC_THRESHOLDS_V2,
    assert_not_outer_test_case,
    compute_exploratory_atlas_context_v2,
    load_fold0_partitions,
    register_patient_to_mni_v2,
    resolve_template_and_atlas_paths_v2,
    sha256_file,
    verify_harvard_oxford_lr_orientation,
    warp_volume_v2,
)
from ..config import PROJECT_ROOT


_ARTIFACT_ROOT = Path(os.getenv("CRANIOVISION_ARTIFACT_ROOT", str(PROJECT_ROOT)))
READONLY_RAW_DATA_DIR = Path(
    os.getenv("CRANIOVISION_DATA_DIR", str(_ARTIFACT_ROOT / "data" / "raw" / "BraTS2024_small_dataset"))
)
READONLY_LEGACY_ATLAS_DIR = Path(
    os.getenv("CRANIOVISION_ATLAS_DIR", str(_ARTIFACT_ROOT / "atlas_data"))
)
READONLY_LEGACY_CACHE_DIR = _ARTIFACT_ROOT / "outputs" / "atlas_cache"

# 6 representative Fold 0 inner-validation scans across 6 distinct patients
# (strictly within val_cases; 0 outer-test scans):
REPRESENTATIVE_VAL_CASES: List[Dict[str, str]] = [
    {
        "case_id": "BraTS-GLI-02244-104",
        "clinical_profile": "Massive R-hemisphere resection cavity (RC 43.4 mL, SNFH 26.7 mL)",
    },
    {
        "case_id": "BraTS-GLI-02194-103",
        "clinical_profile": "Massive L-hemisphere edema + ET + mass effect + cavity (WT 256.0 mL, ET 32.9 mL, RC 9.6 mL)",
    },
    {
        "case_id": "BraTS-GLI-02092-103",
        "clinical_profile": "L-hemisphere postoperative cavity + near-midline edema (RC 11.9 mL, SNFH 55.4 mL)",
    },
    {
        "case_id": "BraTS-GLI-02247-104",
        "clinical_profile": "R-hemisphere lateral cavity + severe baseline shift (RC 13.2 mL, cShift 13.5 mm)",
    },
    {
        "case_id": "BraTS-GLI-02608-105",
        "clinical_profile": "L-hemisphere combined ET + cavity + severe baseline shift (ET 11.5 mL, RC 14.0 mL, cShift 14.4 mm)",
    },
    {
        "case_id": "BraTS-GLI-02609-101",
        "clinical_profile": "L-hemisphere non-cavity ET/NETC/edema lesion + severe baseline shift (ET 9.5 mL, RC 0.0 mL)",
    },
]

METHODS_TO_BENCHMARK: Tuple[str, ...] = ("identity", "rigid", "affine", "syn_masked")


def _find_case_file(raw_dir: Path, case_id: str, suffix: str) -> Path:
    cdir = raw_dir / case_id
    for ext in (".nii.gz", ".nii"):
        p = cdir / f"{case_id}-{suffix}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not find {case_id}-{suffix}.nii[.gz] in {cdir}")


def audit_legacy_cache_readonly() -> Dict[str, Any]:
    """Read-only audit of legacy CranioVision/outputs/atlas_cache to explain non-reuse."""
    entries = []
    if READONLY_LEGACY_CACHE_DIR.exists():
        for d in sorted(READONLY_LEGACY_CACHE_DIR.iterdir()):
            if not d.is_dir():
                continue
            mp = d / "metadata.json"
            meta = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
            files = sorted(f.name for f in d.iterdir() if f.is_file())
            entries.append(
                {
                    "case_id": d.name,
                    "files": files,
                    "atlas_used": meta.get("atlas_used"),
                    "transform_type": meta.get("transform_type"),
                    "registration_mask_used": meta.get("registration_mask_used"),
                    "has_inverse_warp": any("inv" in fn.lower() for fn in files),
                    "has_qc_metrics": "qc" in meta,
                }
            )
    return {
        "legacy_cache_dir": str(READONLY_LEGACY_CACHE_DIR),
        "n_cached_cases": len(entries),
        "all_target_mni2009c": all(
            (e.get("atlas_used") or "").startswith("MNI152NLin2009c") for e in entries
        ),
        "n_with_inverse_warp": sum(1 for e in entries if e["has_inverse_warp"]),
        "n_with_qc_metrics": sum(1 for e in entries if e["has_qc_metrics"]),
        "n_with_cost_mask": sum(1 for e in entries if e["registration_mask_used"]),
        "reuse_allowed": False,
        "non_reuse_reasons": [
            "All legacy entries target MNI152NLin2009cAsym (193x229x193 RAS) instead of MNI152NLin6Asym (182x218x182 LAS) used natively by FSL Harvard-Oxford.",
            "Zero legacy entries store inverse transforms (inv_warp.nii.gz) needed to map Harvard-Oxford back to native patient space.",
            "Zero legacy entries record independent alignment QC metrics or Jacobian plausibility checks.",
            "Most legacy entries (6 of 9) ran without lesion cost-function masking and warped only binary masks rather than discrete 5-class masks.",
        ],
        "entries": entries,
    }


def audit_cohort_headers_and_identity(
    raw_dir: Path,
    tpl_paths: Dict[str, Path],
) -> Dict[str, Any]:
    """Audit coordinate headers and Identity baseline across all 41 Fold 0 inner-val scans."""
    parts = load_fold0_partitions(DEFAULT_SPLIT_MANIFEST)
    val_cases = parts["val_cases"]
    for cid in val_cases:
        assert_not_outer_test_case(cid)

    t6_t1 = ants.image_read(str(tpl_paths["mni6_t1_las"])).numpy().astype(np.float32)
    t6_mask = ants.image_read(str(tpl_paths["mni6_mask_las"])).numpy() > 0.5
    t6_cent = np.argwhere(t6_mask).mean(axis=0)

    # Also compare against legacy MNI152NLin2009cAsym (world-aligned onto MNI6 grid)
    tpl09_t1_p = READONLY_LEGACY_ATLAS_DIR / "MNI152NLin2009cAsym_1mm_T1_brain.nii.gz"
    tpl09_mask_p = READONLY_LEGACY_ATLAS_DIR / "MNI152NLin2009cAsym_1mm_brain_mask.nii.gz"
    ho_sub_img = ants.image_read(str(tpl_paths["ho_subcortical"]))
    t09_t1 = ants.resample_image_to_target(
        ants.image_read(str(tpl09_t1_p)), ho_sub_img, interp_type="linear"
    ).numpy().astype(np.float32)
    t09_mask = (
        ants.resample_image_to_target(
            ants.image_read(str(tpl09_mask_p)), ho_sub_img, interp_type="nearestNeighbor"
        ).numpy()
        > 0.5
    )

    inter_templates = t6_mask & t09_mask
    template_edition_diff = {
        "mni6_vs_mni2009c_world_aligned_mask_dice": round(
            float(2.0 * inter_templates.sum() / (t6_mask.sum() + t09_mask.sum())), 4
        ),
        "mni6_vs_mni2009c_world_aligned_t1_ncc": round(
            float(np.corrcoef(t6_t1[inter_templates], t09_t1[inter_templates])[0, 1]), 4
        ),
    }

    shapes, axcodes, sforms, qforms, affines = set(), set(), set(), set(), set()
    d6_list, n6_list, shift_list, d09_list, n09_list = [], [], [], [], []
    per_case_identity = []

    for cid in val_cases:
        t1_p = _find_case_file(raw_dir, cid, "t1n")
        seg_p = _find_case_file(raw_dir, cid, "seg")
        t1_nib = nib.load(str(t1_p))
        seg_nib = nib.load(str(seg_p))
        shapes.add(tuple(int(x) for x in t1_nib.shape))
        axcodes.add("".join(nib.aff2axcodes(t1_nib.affine)))
        sforms.add(int(t1_nib.header["sform_code"]))
        qforms.add(int(t1_nib.header["qform_code"]))
        affines.add(tuple(np.round(t1_nib.affine, 4).flatten().tolist()))

        t1 = np.asarray(t1_nib.dataobj, dtype=np.float32)
        seg = np.rint(np.asarray(seg_nib.dataobj)).astype(np.int16)
        pb = t1 > 0
        healthy = pb & (seg == 0)

        d6 = float(2.0 * (pb & t6_mask).sum() / (pb.sum() + t6_mask.sum()))
        d09 = float(2.0 * (pb & t09_mask).sum() / (pb.sum() + t09_mask.sum()))
        m6 = healthy & t6_mask
        n6 = float(np.corrcoef(t1[m6], t6_t1[m6])[0, 1]) if m6.sum() > 100 else 0.0
        m09 = healthy & t09_mask
        n09 = float(np.corrcoef(t1[m09], t09_t1[m09])[0, 1]) if m09.sum() > 100 else 0.0
        shift = float(np.linalg.norm(np.argwhere(pb).mean(axis=0) - t6_cent))

        d6_list.append(d6)
        n6_list.append(n6)
        shift_list.append(shift)
        d09_list.append(d09)
        n09_list.append(n09)
        per_case_identity.append(
            {
                "case_id": cid,
                "whole_brain_dice_mni6": round(d6, 4),
                "healthy_ncc_mni6": round(n6, 4),
                "centroid_shift_mm_mni6": round(shift, 2),
                "whole_brain_dice_mni2009c": round(d09, 4),
                "healthy_ncc_mni2009c": round(n09, 4),
            }
        )

    return {
        "n_val_scans_audited": len(val_cases),
        "unique_shapes": [list(s) for s in sorted(shapes)],
        "unique_axcodes": sorted(axcodes),
        "unique_sform_codes": sorted(sforms),
        "unique_qform_codes": sorted(qforms),
        "n_unique_affines": len(affines),
        "affine_ras": np.array(next(iter(affines))).reshape(4, 4).tolist(),
        "template_edition_comparison": template_edition_diff,
        "identity_vs_mni6_summary": {
            "whole_brain_dice_mean": round(float(np.mean(d6_list)), 4),
            "whole_brain_dice_min": round(float(np.min(d6_list)), 4),
            "whole_brain_dice_max": round(float(np.max(d6_list)), 4),
            "n_scans_dice_ge_090": int(sum(1 for d in d6_list if d >= 0.90)),
            "healthy_ncc_mean": round(float(np.mean(n6_list)), 4),
            "healthy_ncc_min": round(float(np.min(n6_list)), 4),
            "healthy_ncc_max": round(float(np.max(n6_list)), 4),
            "centroid_shift_mm_mean": round(float(np.mean(shift_list)), 2),
            "centroid_shift_mm_min": round(float(np.min(shift_list)), 2),
            "centroid_shift_mm_max": round(float(np.max(shift_list)), 2),
        },
        "identity_vs_mni2009c_summary": {
            "whole_brain_dice_mean": round(float(np.mean(d09_list)), 4),
            "healthy_ncc_mean": round(float(np.mean(n09_list)), 4),
        },
        "per_case_identity": per_case_identity,
    }


def _norm_mri(vol: np.ndarray) -> np.ndarray:
    nz = vol[vol > 0]
    if nz.size == 0:
        return np.zeros_like(vol, dtype=np.float32)
    p1, p99 = np.percentile(nz, [1, 99.5])
    if p99 <= p1:
        return np.zeros_like(vol, dtype=np.float32)
    return np.clip((vol - p1) / (p99 - p1), 0.0, 1.0).astype(np.float32)


def generate_method_comparison_overlay_png(
    *,
    case_id: str,
    clinical_profile: str,
    method_results: Dict[str, Dict[str, Any]],
    tpl_paths: Dict[str, Path],
    out_png: Path,
) -> Path:
    """
    Create a crisp tri-planar (Axial, Coronal, Sagittal) visual overlay PNG comparing
    Identity vs. Affine (masked) vs. SyN (lesion/cavity-masked) against MNI152NLin6Asym.

    Overlays:
      - Grayscale warped patient T1n
      - Cyan contour: MNI152NLin6Asym template brain outline
      - Yellow contour: MNI152NLin6Asym lateral ventricles (HO labels 3 Left & 14 Right)
      - Green / Orange subtle contours: Left (3) vs. Right (14) lateral ventricles to confirm 0 L/R flip
      - Magenta contour: warped patient lesion foreground (NETC+SNFH+ET+RC)
    """
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tpl_t1 = ants.image_read(str(tpl_paths["mni6_t1_las"])).numpy().astype(np.float32)
    tpl_mask = ants.image_read(str(tpl_paths["mni6_mask_las"])).numpy() > 0.5
    ho_sub = np.rint(ants.image_read(str(tpl_paths["ho_subcortical"])).numpy()).astype(np.int32)

    left_vent = ho_sub == 3
    right_vent = ho_sub == 14

    # Pick slices showing both ventricles and lesion (use SyN warped lesion centroid for z/y/x, clamped near center)
    syn_seg_p = method_results["syn_masked"]["paths"]["warped_mask_5class"]
    syn_seg = np.rint(ants.image_read(str(syn_seg_p)).numpy()).astype(np.int16)
    fg_ijk = np.argwhere(syn_seg > 0)
    if len(fg_ijk) > 0:
        cx, cy, cz = [int(round(v)) for v in fg_ijk.mean(axis=0)]
    else:
        cx, cy, cz = 90, 109, 91
    # Keep axial/coronal slices in anatomical mid-brain range so ventricles + lesion are visible
    sx = int(np.clip(cx, 55, 125))
    sy = int(np.clip(cy, 80, 145))
    sz = int(np.clip(cz, 70, 115))

    methods_to_plot = [
        ("identity", "Baseline 0: Identity (Direct Grid)"),
        ("affine", "Method 2: ANTs Affine (Masked)"),
        ("syn_masked", "Method 3: ANTs SyN (Lesion/Cavity-Masked)"),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(14.5, 14.2), facecolor="#0b1220")
    fig.subplots_adjust(left=0.03, right=0.98, top=0.855, bottom=0.03, wspace=0.06, hspace=0.20)

    fig.suptitle(
        f"{case_id} — MNI152NLin6Asym Alignment Comparison (Identity vs. Affine vs. Masked SyN)\n"
        f"{clinical_profile}",
        color="#f8fafc",
        fontsize=12.5,
        fontweight="bold",
        y=0.968,
    )

    # Legend banner
    fig.text(
        0.5,
        0.915,
        "Cyan: MNI152NLin6Asym brain outline   |   Green: HO Left Ventricle (#3)   |   "
        "Orange: HO Right Ventricle (#14)   |   Magenta: Warped Lesion/Cavity ({1..4})",
        ha="center",
        va="center",
        color="#cbd5e1",
        fontsize=9.2,
    )

    view_specs = [
        ("Axial", lambda v: np.rot90(v[:, :, sz]), f"z={sz}"),
        ("Coronal", lambda v: np.rot90(v[:, sy, :]), f"y={sy}"),
        ("Sagittal", lambda v: np.rot90(v[sx, :, :]), f"x={sx}"),
    ]

    for row_idx, (mkey, mtitle) in enumerate(methods_to_plot):
        res = method_results[mkey]
        wt1 = _norm_mri(ants.image_read(str(res["paths"]["warped_t1"])).numpy())
        wseg = np.rint(ants.image_read(str(res["paths"]["warped_mask_5class"])).numpy()).astype(np.int16)
        wfg = wseg > 0
        m = res["qc"]["metrics"]
        qc_tag = "QC PASS" if res["qc"]["qc_passed"] else "QC FAIL"
        qc_color = "#22c55e" if res["qc"]["qc_passed"] else "#ef4444"
        jac = m.get("jacobian")
        j_txt = (
            f" | min(J)={jac['min_det_j_healthy']:.2f}, J<=0:{jac['pct_nonpositive_healthy']:.2f}%"
            if jac
            else ""
        )
        row_stats = (
            f"{mtitle}  [{qc_tag}]\n"
            f"Healthy Dice={m['healthy_brain_dice']:.4f} | NCC={m['healthy_ncc']:.4f} | "
            f"MI={m['healthy_mi']:.3f} | cShift={m['brain_centroid_shift_mm']:.2f}mm{j_txt}"
        )

        for col_idx, (vname, slicer, coord_txt) in enumerate(view_specs):
            ax = axes[row_idx, col_idx]
            ax.set_facecolor("#0b1220")
            img2d = slicer(wt1)
            ax.imshow(img2d, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")

            # Overlay contours
            t_b = find_boundaries(slicer(tpl_mask), mode="inner")
            lv_b = find_boundaries(slicer(left_vent), mode="inner")
            rv_b = find_boundaries(slicer(right_vent), mode="inner")
            fg_b = find_boundaries(slicer(wfg), mode="inner")

            rgba = np.zeros((*img2d.shape, 4), dtype=np.float32)
            rgba[t_b] = [0.0, 0.90, 1.0, 0.85]       # Cyan: template brain outline
            rgba[lv_b] = [0.13, 0.88, 0.45, 0.95]    # Green: Left ventricle
            rgba[rv_b] = [1.0, 0.62, 0.08, 0.95]     # Orange: Right ventricle
            rgba[fg_b] = [0.95, 0.25, 0.85, 0.90]    # Magenta: warped lesion/cavity
            ax.imshow(rgba, interpolation="nearest")

            if col_idx == 1:
                ax.set_title(row_stats, color=qc_color, fontsize=9.3, fontweight="bold", pad=6)
            else:
                ax.set_title(f"{vname} ({coord_txt})", color="#94a3b8", fontsize=8.8, pad=4)

            # Orientation markers on Axial and Coronal views (LAS array -> rot90: left side of image = Right? Let's label accurately!)
            # Let's check exact image-left/image-right for LAS volume sliced at [:, :, sz] and rot90(k=1):
            # In v[:, :, sz], axis 0 = i (R->L in LAS, i=0 is x_RAS=+90 Right, i=181 is x_RAS=-91 Left),
            # axis 1 = j (P->A, j=0 is Posterior, j=217 is Anterior).
            # After np.rot90(v2d, k=1): row 0 = j_max (Anterior top!), col 0 = i_min (Right on image-left, radiological convention!), col max = i_max (Left on image-right!).
            if vname in ("Axial", "Coronal"):
                ax.text(
                    0.02, 0.5, "R", transform=ax.transAxes, color="#fb923c",
                    fontsize=9, fontweight="bold", va="center", ha="left",
                )
                ax.text(
                    0.98, 0.5, "L", transform=ax.transAxes, color="#4ade80",
                    fontsize=9, fontweight="bold", va="center", ha="right",
                )
            ax.axis("off")

    fig.savefig(out_png, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_png


def run_feasibility_benchmark(
    *,
    raw_dir: Path = READONLY_RAW_DATA_DIR,
    output_dir: Path = DEFAULT_FEASIBILITY_DIR,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """Run the full Feature 2 feasibility audit, benchmark, ablation, and overlay generation."""
    output_dir.mkdir(parents=True, exist_ok=True)
    template_dir = output_dir / "templates"
    cache_dir = output_dir / "cache"
    overlay_dir = output_dir / "overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 76)
    print("CranioVision v2 — Feature 2 Atlas & Registration Feasibility Benchmark")
    print("=" * 76)

    # 1. Resolve template & atlas paths + verify L/R orientation
    tpl_paths = resolve_template_and_atlas_paths_v2(template_dir=template_dir)
    lr_audit = verify_harvard_oxford_lr_orientation(tpl_paths["ho_subcortical"])
    print(
        f"[F2-1] Harvard-Oxford L/R verification: verified={lr_audit['lr_verified']} "
        f"| RAS Left mean={lr_audit['ras_left_x_mean_mm']}mm, Right mean={lr_audit['ras_right_x_mean_mm']}mm "
        f"| LPS Left mean={lr_audit['lps_left_x_mean_mm']}mm, Right mean={lr_audit['lps_right_x_mean_mm']}mm "
        f"| max RAS<->LPS err={lr_audit['max_ras_lps_conversion_error_mm']}mm"
    )

    legacy_cache_audit = audit_legacy_cache_readonly()
    print(
        f"[F2-1] Legacy atlas_cache audit: {legacy_cache_audit['n_cached_cases']} cases, "
        f"all MNI2009c={legacy_cache_audit['all_target_mni2009c']}, "
        f"inv_warp={legacy_cache_audit['n_with_inverse_warp']}, "
        f"qc={legacy_cache_audit['n_with_qc_metrics']}, reuse_allowed={legacy_cache_audit['reuse_allowed']}"
    )

    cohort_audit = audit_cohort_headers_and_identity(raw_dir, tpl_paths)
    s6 = cohort_audit["identity_vs_mni6_summary"]
    print(
        f"[F2-1] All 41 Fold 0 inner-val Identity vs MNI152NLin6Asym: "
        f"Dice mean={s6['whole_brain_dice_mean']} (min={s6['whole_brain_dice_min']}, max={s6['whole_brain_dice_max']}, "
        f"n>=0.90: {s6['n_scans_dice_ge_090']}/41) | "
        f"NCC mean={s6['healthy_ncc_mean']} | cShift mean={s6['centroid_shift_mm_mean']}mm"
    )

    # 2. Verify all 6 representative cases are strictly Fold 0 inner-val (0 outer-test!)
    parts = load_fold0_partitions(DEFAULT_SPLIT_MANIFEST)
    val_set = set(parts["val_cases"])
    for item in REPRESENTATIVE_VAL_CASES:
        cid = item["case_id"]
        assert_not_outer_test_case(cid)
        if cid not in val_set:
            raise ValueError(f"{cid} is not in Fold 0 val_cases!")

    # 3. Run 4 methods across 6 representative cases
    benchmark_cases: Dict[str, Any] = {}
    overlay_paths: Dict[str, str] = {}

    for item in REPRESENTATIVE_VAL_CASES:
        cid = item["case_id"]
        profile = item["clinical_profile"]
        t1_p = _find_case_file(raw_dir, cid, "t1n")
        seg_p = _find_case_file(raw_dir, cid, "seg")
        print(f"\n--- Case {cid}: {profile} ---")

        case_methods: Dict[str, Dict[str, Any]] = {}
        for method in METHODS_TO_BENCHMARK:
            res = register_patient_to_mni_v2(
                case_id=cid,
                t1_path=t1_p,
                lesion_mask_path=seg_p,
                method=method,
                cache_dir=cache_dir,
                template_dir=template_dir,
                use_cache=use_cache,
                enforce_outer_test_lock=True,
            )
            case_methods[method] = res
            m = res["qc"]["metrics"]
            j = m.get("jacobian")
            j_str = (
                f"Jmin={j['min_det_j_healthy']:.3f} J<=0={j['pct_nonpositive_healthy']:.4f}%"
                if j
                else "J=n/a"
            )
            print(
                f"  {method:<12} | t={res['metadata']['elapsed_seconds']:5.1f}s | "
                f"wholeD={m['whole_brain_dice']:.4f} healthyD={m['healthy_brain_dice']:.4f} "
                f"NCC={m['healthy_ncc']:.4f} MI={m['healthy_mi']:.4f} "
                f"cShift={m['brain_centroid_shift_mm']:.2f}mm LR={m['lr_hemisphere_agreement_pct']:.2f}% "
                f"{j_str} | QC={'PASS' if res['qc']['qc_passed'] else 'FAIL'}"
            )

        # Compute exploratory multi-compartment atlas context for syn_masked (QC-gated!)
        atlas_ctx_syn = compute_exploratory_atlas_context_v2(
            native_mask_path=seg_p,
            registration_result=case_methods["syn_masked"],
        )
        # Also verify QC-suppression works on Identity (which fails QC!)
        atlas_ctx_id = compute_exploratory_atlas_context_v2(
            native_mask_path=seg_p,
            registration_result=case_methods["identity"],
        )

        # Generate tri-planar visual overlay PNG
        png_path = overlay_dir / f"{cid}_alignment_overlay.png"
        generate_method_comparison_overlay_png(
            case_id=cid,
            clinical_profile=profile,
            method_results=case_methods,
            tpl_paths=tpl_paths,
            out_png=png_path,
        )
        overlay_paths[cid] = str(png_path)
        print(f"  [overlay] saved -> {png_path}")

        benchmark_cases[cid] = {
            "clinical_profile": profile,
            "methods": {
                mkey: {
                    "elapsed_seconds": r["metadata"]["elapsed_seconds"],
                    "from_cache": r["from_cache"],
                    "qc": r["qc"],
                    "artifact_paths": r["paths"],
                }
                for mkey, r in case_methods.items()
            },
            "exploratory_atlas_context_syn_masked": atlas_ctx_syn,
            "exploratory_atlas_context_identity_suppression_check": {
                "atlas_available": atlas_ctx_id["atlas_available"],
                "status": atlas_ctx_id["status"],
                "suppression_reasons": atlas_ctx_id["suppression_reasons"],
            },
            "overlay_png": str(png_path),
        }

    # 4. Masked vs. Unmasked SyN ablation on the two hardest cavity/mass-effect scans
    print("\n--- Ablation: Lesion/Cavity-Masked SyN vs. Unmasked SyN ---")
    ablation_cases = ["BraTS-GLI-02244-104", "BraTS-GLI-02194-103"]
    ablation_results: Dict[str, Any] = {}
    for cid in ablation_cases:
        t1_p = _find_case_file(raw_dir, cid, "t1n")
        seg_p = _find_case_file(raw_dir, cid, "seg")
        # Run SyN without lesion cost-function masking (lesion_mask_path=None), then warp seg for comparison
        res_unmasked = register_patient_to_mni_v2(
            case_id=cid,
            t1_path=t1_p,
            lesion_mask_path=None,
            method="syn",
            cache_dir=cache_dir / "_ablation_unmasked",
            template_dir=template_dir,
            use_cache=use_cache,
            enforce_outer_test_lock=True,
        )
        # Warp the seg with the unmasked transform to check Jacobian inside the lesion/cavity vs healthy brain
        fixed_t1 = ants.image_read(str(tpl_paths["mni6_t1_las"]))
        seg_img = ants.image_read(str(seg_p))
        wseg_unmasked = warp_volume_v2(
            seg_img, fixed_t1, res_unmasked["paths"]["fwd_transforms"], volume_type="discrete_mask"
        )
        wseg_unmasked_arr = np.rint(wseg_unmasked.numpy()).astype(np.int16)
        # Compare Jacobian inside lesion/cavity between masked vs unmasked SyN
        warp_unm = next(p for p in res_unmasked["paths"]["fwd_transforms"] if p.endswith(".nii.gz"))
        jac_unm = ants.create_jacobian_determinant_image(fixed_t1, warp_unm, do_log=False).numpy()
        les_unm = wseg_unmasked_arr > 0

        res_masked = benchmark_cases[cid]["methods"]["syn_masked"]
        warp_m = next(p for p in res_masked["artifact_paths"]["fwd_transforms"] if p.endswith(".nii.gz"))
        jac_m = ants.create_jacobian_determinant_image(fixed_t1, warp_m, do_log=False).numpy()
        wseg_m_arr = np.rint(
            ants.image_read(str(res_masked["artifact_paths"]["warped_mask_5class"])).numpy()
        ).astype(np.int16)
        les_m = wseg_m_arr > 0

        native_fg_ml = round(float(np.sum(np.rint(seg_img.numpy()) > 0)) / 1000.0, 3)
        masked_fg_ml = round(float(np.sum(les_m)) / 1000.0, 3)
        unmasked_fg_ml = round(float(np.sum(les_unm)) / 1000.0, 3)

        ablation_results[cid] = {
            "native_fg_ml": native_fg_ml,
            "syn_masked": {
                "healthy_brain_dice": res_masked["qc"]["metrics"]["healthy_brain_dice"],
                "healthy_ncc": res_masked["qc"]["metrics"]["healthy_ncc"],
                "warped_fg_ml": masked_fg_ml,
                "fg_volume_ratio": round(masked_fg_ml / max(native_fg_ml, 1e-6), 4),
                "lesion_jac_min": round(float(jac_m[les_m].min()), 4),
                "lesion_jac_max": round(float(jac_m[les_m].max()), 4),
                "lesion_jac_pct_nonpos": round(float(100.0 * (jac_m[les_m] <= 0).mean()), 6),
                "healthy_jac_min": res_masked["qc"]["metrics"]["jacobian"]["min_det_j_healthy"],
                "healthy_jac_pct_nonpos": res_masked["qc"]["metrics"]["jacobian"]["pct_nonpositive_healthy"],
            },
            "syn_unmasked": {
                "whole_brain_dice": res_unmasked["qc"]["metrics"]["whole_brain_dice"],
                "healthy_ncc": res_unmasked["qc"]["metrics"]["healthy_ncc"],
                "warped_fg_ml": unmasked_fg_ml,
                "fg_volume_ratio": round(unmasked_fg_ml / max(native_fg_ml, 1e-6), 4),
                "lesion_jac_min": round(float(jac_unm[les_unm].min()), 4),
                "lesion_jac_max": round(float(jac_unm[les_unm].max()), 4),
                "lesion_jac_pct_nonpos": round(float(100.0 * (jac_unm[les_unm] <= 0).mean()), 6),
                "healthy_jac_min": res_unmasked["qc"]["metrics"]["jacobian"]["min_det_j_healthy"],
                "healthy_jac_pct_nonpos": res_unmasked["qc"]["metrics"]["jacobian"]["pct_nonpositive_healthy"],
            },
        }
        print(
            f"  {cid}: native_FG={native_fg_ml}mL | "
            f"masked_FG={masked_fg_ml}mL (lesion J=[{ablation_results[cid]['syn_masked']['lesion_jac_min']}, {ablation_results[cid]['syn_masked']['lesion_jac_max']}]) | "
            f"unmasked_FG={unmasked_fg_ml}mL (lesion J=[{ablation_results[cid]['syn_unmasked']['lesion_jac_min']}, {ablation_results[cid]['syn_unmasked']['lesion_jac_max']}])"
        )

    # 5. Aggregate method comparison table & F2-4 Verdict
    method_aggregates: Dict[str, Any] = {}
    for mkey in METHODS_TO_BENCHMARK:
        rows = [benchmark_cases[item["case_id"]]["methods"][mkey] for item in REPRESENTATIVE_VAL_CASES]
        wd = [r["qc"]["metrics"]["whole_brain_dice"] for r in rows]
        hd = [r["qc"]["metrics"]["healthy_brain_dice"] for r in rows]
        ncc = [r["qc"]["metrics"]["healthy_ncc"] for r in rows]
        mi = [r["qc"]["metrics"]["healthy_mi"] for r in rows]
        nmi = [r["qc"]["metrics"]["healthy_nmi"] for r in rows]
        cs = [r["qc"]["metrics"]["brain_centroid_shift_mm"] for r in rows]
        lr = [r["qc"]["metrics"]["lr_hemisphere_agreement_pct"] for r in rows]
        flips = sum(1 for r in rows if r["qc"]["metrics"]["lesion_lr_flip"])
        disc = sum(1 for r in rows if r["qc"]["metrics"]["discrete_labels_preserved"])
        qc_pass = sum(1 for r in rows if r["qc"]["qc_passed"])
        times = [r["elapsed_seconds"] for r in rows]
        jacs = [r["qc"]["metrics"]["jacobian"] for r in rows if r["qc"]["metrics"]["jacobian"]]
        method_aggregates[mkey] = {
            "n_cases": len(rows),
            "qc_pass_count": qc_pass,
            "qc_pass_rate_pct": round(100.0 * qc_pass / len(rows), 2),
            "whole_brain_dice_mean": round(float(np.mean(wd)), 4),
            "whole_brain_dice_min": round(float(np.min(wd)), 4),
            "healthy_brain_dice_mean": round(float(np.mean(hd)), 4),
            "healthy_brain_dice_min": round(float(np.min(hd)), 4),
            "healthy_ncc_mean": round(float(np.mean(ncc)), 4),
            "healthy_ncc_min": round(float(np.min(ncc)), 4),
            "healthy_mi_mean": round(float(np.mean(mi)), 4),
            "healthy_nmi_mean": round(float(np.mean(nmi)), 4),
            "centroid_shift_mm_mean": round(float(np.mean(cs)), 3),
            "centroid_shift_mm_max": round(float(np.max(cs)), 3),
            "lr_agreement_min_pct": round(float(np.min(lr)), 4),
            "lr_flip_count": flips,
            "discrete_label_preservation_count": disc,
            "runtime_sec_mean": round(float(np.mean(times)), 2),
            "runtime_sec_max": round(float(np.max(times)), 2),
            "jacobian_min_across_cases": (
                round(min(j["min_det_j_healthy"] for j in jacs), 4) if jacs else None
            ),
            "jacobian_max_nonpositive_pct": (
                round(max(j["pct_nonpositive_healthy"] for j in jacs), 6) if jacs else None
            ),
        }

    # Evaluate F2-4 Go/No-Go decision gate on syn_masked
    syn_agg = method_aggregates["syn_masked"]
    id_agg = method_aggregates["identity"]
    f2_4_checks = {
        "pass_rate_ge_80pct": syn_agg["qc_pass_rate_pct"] >= 80.0,
        "healthy_dice_ge_090_on_passing": syn_agg["healthy_brain_dice_min"] >= 0.90,
        "positive_ncc_mi_improvement_over_identity": (
            syn_agg["healthy_ncc_mean"] > id_agg["healthy_ncc_mean"] + 0.30
            and syn_agg["healthy_mi_mean"] > id_agg["healthy_mi_mean"] + 0.25
        ),
        "zero_lr_flips_and_verified_ho": (
            syn_agg["lr_flip_count"] == 0
            and syn_agg["lr_agreement_min_pct"] >= 99.0
            and lr_audit["lr_verified"]
        ),
        "diffeomorphic_plausibility": (
            syn_agg["jacobian_max_nonpositive_pct"] is not None
            and syn_agg["jacobian_max_nonpositive_pct"] < 0.5
            and syn_agg["jacobian_min_across_cases"] > 0.0
        ),
        "discrete_5label_preservation_100pct": (
            syn_agg["discrete_label_preservation_count"] == syn_agg["n_cases"]
        ),
        "practical_cpu_runtime_with_caching": syn_agg["runtime_sec_max"] <= 180.0,
        "qc_suppression_verified_on_failed_baseline": all(
            not benchmark_cases[item["case_id"]]["exploratory_atlas_context_identity_suppression_check"]["atlas_available"]
            for item in REPRESENTATIVE_VAL_CASES
        ),
    }

    verdict = "CONDITIONAL GO" if all(f2_4_checks.values()) else "NO-GO"

    summary = {
        "provenance": {
            **ATLAS_PROVENANCE_V2,
            "template_files": {
                k: {"path": str(v), "sha256": sha256_file(v)}
                for k, v in tpl_paths.items()
            },
        },
        "qc_thresholds": QC_THRESHOLDS_V2,
        "harvard_oxford_lr_audit": lr_audit,
        "legacy_cache_audit": legacy_cache_audit,
        "fold0_val_41_cohort_audit": cohort_audit,
        "representative_cases": REPRESENTATIVE_VAL_CASES,
        "method_aggregates": method_aggregates,
        "ablation_masked_vs_unmasked_syn": ablation_results,
        "per_case_results": benchmark_cases,
        "overlay_pngs": overlay_paths,
        "f2_4_gate_checks": f2_4_checks,
        "feature_2_ui_verdict": verdict,
    }

    out_json = output_dir / "feasibility_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 76)
    print("AGGREGATE METHOD COMPARISON (6 Representative Fold 0 Inner-Val Cases)")
    print("=" * 76)
    print(
        f"{'Method':<12} {'QC Pass':>8} {'WholeD':>7} {'HlthD':>7} {'NCC':>7} {'MI':>7} "
        f"{'cShift':>7} {'LR%':>7} {'Jmin':>6} {'J<=0%':>7} {'Time':>7}"
    )
    for mkey in METHODS_TO_BENCHMARK:
        a = method_aggregates[mkey]
        jmin = f"{a['jacobian_min_across_cases']:.3f}" if a["jacobian_min_across_cases"] is not None else "n/a"
        jneg = f"{a['jacobian_max_nonpositive_pct']:.3f}%" if a["jacobian_max_nonpositive_pct"] is not None else "n/a"
        print(
            f"{mkey:<12} {a['qc_pass_count']}/{a['n_cases']:<6} "
            f"{a['whole_brain_dice_mean']:7.4f} {a['healthy_brain_dice_mean']:7.4f} "
            f"{a['healthy_ncc_mean']:7.4f} {a['healthy_mi_mean']:7.4f} "
            f"{a['centroid_shift_mm_mean']:6.2f}m {a['lr_agreement_min_pct']:6.2f}% "
            f"{jmin:>6} {jneg:>7} {a['runtime_sec_mean']:6.1f}s"
        )
    print("=" * 76)
    print(f"F2-4 Gate Checks: {f2_4_checks}")
    print(f"FEATURE 2 UI VERDICT: {verdict}")
    print(f"Saved summary JSON -> {out_json}")
    return summary


if __name__ == "__main__":
    os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "4")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    run_feasibility_benchmark()
