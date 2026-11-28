"""
CranioVision Milestone 2B.1 — Full-cohort audit of deterministic v2 preprocessing
and native-space restoration.

For every scan in the approved patient-grouped manifest this audit verifies:
  - finite raw image values and valid raw labels (``0..4``),
  - modality-modality and image-label alignment (shape + affine),
  - finite preprocessed images, fixed dtypes, and padded-shape constraints,
  - zero per-class annotated-voxel loss through deterministic foreground cropping,
  - bit-identical image outputs and image-pipeline records with vs. without labels,
  - exact label restoration (after NIfTI serialisation) to the original shape,
    affine, and orientation,
  - exact restoration of the image-derived foreground mask,
  - image restoration + de-normalisation back to the raw intensities,
  - per-channel z-score statistics (mean ~ 0, std ~ 1 inside the foreground).

Outputs (separate from Milestone 1 / 2A outputs):
  outputs/audit/milestone2b1/preprocessing_case_audit_v2.csv
  outputs/audit/milestone2b1/preprocessing_records_v2.jsonl
  outputs/audit/milestone2b1/preprocessing_audit_summary_v2.json

CLI::

    python -m src.cranovision.analysis.preprocessing_v2_audit --workers 3
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import nibabel as nib
import numpy as np
from nibabel.orientations import aff2axcodes

from ..config import OUTPUTS_DIR, RAW_DATA_DIR
from ..data.labels_v2 import LABEL_SCHEMA_VERSION, validate_raw_labels
from ..data.patient_splits import DEFAULT_MANIFEST_PATH
from ..data.preprocessing_v2 import (
    DEFAULT_PREPROCESS_CONFIG_V2,
    IMAGE_DTYPE_V2,
    LABEL_DTYPE_V2,
    PREPROCESSING_VERSION,
    PreprocessConfigV2,
    check_case_geometry_v2,
    denormalize_native_image,
    load_case_v2,
    load_verified_manifest_v2,
    manifest_all_case_ids,
    preprocess_case,
    preprocessing_spec_v2,
    resolve_case_paths_v2,
    restore_label_to_native_nifti,
    restore_to_native,
)
from .dataset_audit import parse_case_id

AUDIT_SCHEMA_VERSION = "2b1.1.0"
DEFAULT_OUT_DIR = OUTPUTS_DIR / "audit" / "milestone2b1"
FIXED_EXAMPLE_CASES = ("BraTS-GLI-02143-104", "BraTS-GLI-02247-101")

IMAGE_ROUNDTRIP_REL_TOL = 1e-4   # max |restored*std+mean - raw| / std
NORM_MEAN_TOL = 1e-3
NORM_STD_TOL = 1e-3

CHECK_COLUMNS: Sequence[str] = (
    "check_raw_images_finite",
    "check_labels_valid",
    "check_modalities_aligned",
    "check_image_label_aligned",
    "check_preprocessed_finite",
    "check_dtypes",
    "check_padded_shape",
    "check_zero_label_loss",
    "check_image_only_equivalent",
    "check_label_roundtrip_exact",
    "check_restored_nifti_geometry",
    "check_foreground_mask_roundtrip",
    "check_image_roundtrip",
    "check_normalization",
)

CHECK_DESCRIPTIONS: Dict[str, str] = {
    "check_raw_images_finite": "All raw MRI voxels finite (no NaN/Inf) in all 4 channels",
    "check_labels_valid": "Raw labels integer-valued and within {0,1,2,3,4}",
    "check_modalities_aligned": "t1n/t1c/t2w/t2f share identical shape and affine",
    "check_image_label_aligned": "Segmentation shares image shape and affine",
    "check_preprocessed_finite": "Preprocessed image finite",
    "check_dtypes": "Preprocessed image float32, label uint8",
    "check_padded_shape": "Every axis >= 128 and divisible by 32",
    "check_zero_label_loss": "Zero annotated voxels lost per class (NETC/SNFH/ET/RC) by cropping",
    "check_image_only_equivalent": "Image output, foreground mask, and image record identical with vs. without labels",
    "check_label_roundtrip_exact": "Restored label (after NIfTI serialisation) identical to raw label",
    "check_restored_nifti_geometry": "Restored NIfTI shape, affine, and orientation match the input",
    "check_foreground_mask_roundtrip": "Restored image-derived foreground mask identical to native mask",
    "check_image_roundtrip": f"Restored + de-normalised images match raw (rel. err <= {IMAGE_ROUNDTRIP_REL_TOL})",
    "check_normalization": f"Per-channel foreground mean within {NORM_MEAN_TOL} of 0 and std within {NORM_STD_TOL} of 1",
}

LABEL_CODES = ("NETC", "SNFH", "ET", "RC")


def _fmt_triplet(v: Optional[Sequence[Any]]) -> str:
    return "" if v is None else "x".join(str(int(x)) for x in v)


def audit_case_preprocessing_v2(
    case_id: str,
    data_dir: Path = RAW_DATA_DIR,
    config: PreprocessConfigV2 = DEFAULT_PREPROCESS_CONFIG_V2,
) -> Dict[str, Any]:
    """Run every Milestone 2B.1 check on one case and return ``{"row": ..., "record": ...}``."""
    t0 = time.perf_counter()
    pid = parse_case_id(case_id)[0]
    row: Dict[str, Any] = {"case_id": case_id, "patient_id": pid, "error": ""}
    for c in CHECK_COLUMNS:
        row[c] = False
    record: Optional[Dict[str, Any]] = None

    try:
        paths = resolve_case_paths_v2(Path(data_dir) / case_id, case_id, require_label=True)
        loaded = load_case_v2(paths, case_id=case_id, include_label=True, modality_order=config.modality_order)

        # Raw image finiteness & label validity
        nonfinite = int(sum(int((~np.isfinite(a)).sum()) for a in loaded.images))
        row["raw_nonfinite_voxels"] = nonfinite
        row["check_raw_images_finite"] = nonfinite == 0
        try:
            validate_raw_labels(loaded.label, context=case_id)
            row["check_labels_valid"] = True
        except ValueError as exc:
            row["error"] += f"labels: {exc}; "

        geo = check_case_geometry_v2(
            loaded.images, loaded.image_affines, loaded.label, loaded.label_affine,
            affine_tolerance=config.affine_tolerance,
        )
        row["native_shape"] = _fmt_triplet(geo["native_shape"])
        row["native_axcodes"] = geo["native_axcodes"]
        row["label_axcodes"] = geo["label_axcodes"]
        row["max_modality_affine_diff"] = geo["max_modality_affine_diff"]
        row["max_label_affine_diff"] = geo["max_label_affine_diff"]
        row["check_modalities_aligned"] = bool(geo["modalities_aligned"])
        row["check_image_label_aligned"] = bool(geo["image_label_aligned"])
        if not (row["check_raw_images_finite"] and row["check_labels_valid"]
                and row["check_modalities_aligned"] and row["check_image_label_aligned"]):
            raise RuntimeError("input integrity checks failed; preprocessing skipped")

        ref_aff = loaded.image_affines[0]
        res_lbl = preprocess_case(
            loaded.images, ref_aff, loaded.label, label_affine=loaded.label_affine,
            case_id=case_id, config=config,
        )
        res_img = preprocess_case(loaded.images, ref_aff, None, case_id=case_id, config=config)
        record = res_lbl.record
        ip = record["image_pipeline"]
        lp = record["label_pipeline"]

        row["native_zooms_mm"] = "x".join(f"{z:g}" for z in ip["native"]["zooms_mm"])
        row["resampled"] = bool(ip["spacing"]["resampled"])
        row["fg_bbox_start"] = _fmt_triplet(ip["foreground_crop"]["bbox_start"])
        row["fg_bbox_end"] = _fmt_triplet(ip["foreground_crop"]["bbox_end_exclusive"])
        cs = ip["foreground_crop"]["crop_shape"]
        fs = ip["padding"]["final_shape"]
        row["crop_shape"] = _fmt_triplet(cs)
        for ax, n in zip("xyz", cs):
            row[f"crop_{ax}"] = int(n)
        row["final_shape"] = _fmt_triplet(fs)
        row["pad_before"] = _fmt_triplet(ip["padding"]["pad_before"])
        row["pad_after"] = _fmt_triplet(ip["padding"]["pad_after"])
        row["n_foreground_voxels"] = ip["foreground_crop"]["n_foreground_voxels"]
        row["crop_fraction_of_native"] = round(float(np.prod(cs)) / float(np.prod(ip["native"]["shape"])), 4)

        for code in LABEL_CODES:
            row[f"raw_{code.lower()}"] = lp["counts_native"][code]
            row[f"pp_{code.lower()}"] = lp["counts_preprocessed"][code]
            row[f"lost_{code.lower()}"] = lp["voxels_lost_by_crop"][code]
        row["label_voxels_outside_image_fg"] = lp["label_voxels_outside_image_foreground"]
        row["min_label_to_crop_boundary_vox"] = lp["min_label_distance_to_crop_boundary_vox"]
        row["min_label_to_volume_edge_vox"] = lp["min_label_distance_to_volume_edge_vox"]

        row["check_preprocessed_finite"] = bool(np.all(np.isfinite(res_lbl.image)))
        row["check_dtypes"] = bool(res_lbl.image.dtype == IMAGE_DTYPE_V2 and res_lbl.label.dtype == LABEL_DTYPE_V2
                                   and res_img.image.dtype == IMAGE_DTYPE_V2)
        row["check_padded_shape"] = bool(
            all(int(n) >= int(m) and int(n) % config.pad_divisor == 0 for n, m in zip(fs, config.min_spatial_size))
            and tuple(res_lbl.image.shape) == (len(config.modality_order),) + tuple(fs)
            and tuple(res_lbl.label.shape) == (1,) + tuple(fs)
        )
        row["check_zero_label_loss"] = bool(
            lp["total_foreground_voxels_lost"] == 0
            and all(lp["counts_native"][k] == lp["counts_preprocessed"][k] for k in LABEL_CODES)
        )
        row["check_image_only_equivalent"] = bool(
            np.array_equal(res_lbl.image, res_img.image)
            and np.array_equal(res_lbl.foreground_mask, res_img.foreground_mask)
            and res_lbl.record["image_pipeline"] == res_img.record["image_pipeline"]
            and res_img.label is None
        )

        # Label restoration through an in-memory NIfTI serialisation round trip
        raw_lbl_u8 = np.rint(loaded.label).astype(LABEL_DTYPE_V2)
        nii = restore_label_to_native_nifti(res_lbl.label, record, reference_header=loaded.label_header)
        nii2 = nib.Nifti1Image.from_bytes(nii.to_bytes())
        restored_lbl = np.asarray(nii2.dataobj)
        row["label_roundtrip_mismatch_voxels"] = (
            int(np.count_nonzero(restored_lbl != raw_lbl_u8)) if restored_lbl.shape == raw_lbl_u8.shape else -1
        )
        row["check_label_roundtrip_exact"] = bool(
            restored_lbl.shape == raw_lbl_u8.shape and np.array_equal(restored_lbl, raw_lbl_u8)
        )
        aff_diff_seg = float(np.max(np.abs(nii2.affine - loaded.label_affine)))
        aff_diff_img = float(np.max(np.abs(nii2.affine - ref_aff)))
        row["restored_affine_max_diff"] = max(aff_diff_seg, aff_diff_img)
        row["restored_axcodes"] = "".join(aff2axcodes(nii2.affine))
        row["check_restored_nifti_geometry"] = bool(
            tuple(nii2.shape) == tuple(geo["native_shape"])
            and aff_diff_seg <= 1e-5 and aff_diff_img <= 1e-5
            and row["restored_axcodes"] == geo["native_axcodes"] == geo["label_axcodes"]
            and np.asarray(nii2.dataobj).dtype == LABEL_DTYPE_V2
        )

        # Foreground mask + image restoration
        native_stack = np.stack(loaded.images, axis=0)
        native_fg = np.any(native_stack != 0, axis=0)
        restored_fg = restore_to_native(res_img.foreground_mask.astype(LABEL_DTYPE_V2), record, is_label=True).astype(bool)
        row["check_foreground_mask_roundtrip"] = bool(np.array_equal(restored_fg, native_fg))

        restored_img = restore_to_native(res_img.image, record, is_label=False)
        denorm = denormalize_native_image(restored_img, restored_fg, record)
        rel_errs = []
        for c, st in enumerate(ip["normalization"]["per_channel"]):
            err = float(np.max(np.abs(denorm[c] - native_stack[c].astype(np.float64))))
            rel_errs.append(err / max(st["std"], 1e-12))
        outside_zero = bool(np.all(restored_img[:, ~restored_fg] == 0))
        row["image_roundtrip_max_rel_err"] = float(max(rel_errs))
        row["check_image_roundtrip"] = bool(max(rel_errs) <= IMAGE_ROUNDTRIP_REL_TOL and outside_zero)

        # Normalisation statistics inside the foreground
        fgm = res_img.foreground_mask
        mean_dev, std_dev = 0.0, 0.0
        degenerate = False
        for c, st in enumerate(ip["normalization"]["per_channel"]):
            v = res_img.image[c][fgm].astype(np.float64)
            mean_dev = max(mean_dev, abs(float(v.mean())))
            std_dev = max(std_dev, abs(float(v.std()) - 1.0))
            degenerate = degenerate or bool(st["degenerate"])
            row[f"raw_mean_{st['modality']}"] = round(st["mean"], 4)
            row[f"raw_std_{st['modality']}"] = round(st["std"], 4)
        row["norm_max_abs_mean"] = mean_dev
        row["norm_max_abs_std_minus_1"] = std_dev
        row["norm_degenerate_channel"] = degenerate
        row["check_normalization"] = bool(mean_dev <= NORM_MEAN_TOL and std_dev <= NORM_STD_TOL and not degenerate)

    except Exception as exc:  # recorded explicitly; audit status reflects the failure
        row["error"] += f"{type(exc).__name__}: {exc}"

    row["all_checks_passed"] = bool(all(row[c] for c in CHECK_COLUMNS) and not row["error"])
    row["seconds"] = round(time.perf_counter() - t0, 2)
    return {"row": row, "record": record}


def _audit_worker(args: Sequence[Any]) -> Dict[str, Any]:
    case_id, data_dir, cfg_dict = args
    cfg = PreprocessConfigV2(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in cfg_dict.items()})
    return audit_case_preprocessing_v2(case_id, Path(data_dir), cfg)


def select_roundtrip_examples(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Recorded rule: two fixed Milestone 1/2A reference cases + the closest-to-crop-boundary case."""
    by_id = {r["case_id"]: r for r in rows}
    chosen: List[Dict[str, str]] = []
    for cid, role in zip(FIXED_EXAMPLE_CASES, ("netc_present (Milestone 1/2A example)", "small_lesion (Milestone 1 example)")):
        if cid in by_id:
            chosen.append({"case_id": cid, "role": role})
    candidates = [
        r for r in rows
        if r.get("min_label_to_crop_boundary_vox") not in (None, "") and r["case_id"] not in FIXED_EXAMPLE_CASES
    ]
    if candidates:
        b = min(candidates, key=lambda r: (int(r["min_label_to_crop_boundary_vox"]), r["case_id"]))
        chosen.append({"case_id": b["case_id"], "role": f"closest annotation to crop boundary ({b['min_label_to_crop_boundary_vox']} vox)"})
    return {
        "selection_rule": (
            "Fixed: BraTS-GLI-02143-104 (Milestone 1 netc_present / Milestone 2A example) and "
            "BraTS-GLI-02247-101 (Milestone 1 small_lesion). Data-driven: the remaining case with the "
            "minimum annotation-to-crop-boundary distance (tie-break: smallest case_id)."
        ),
        "examples": chosen,
    }


def _summary_stats(values: Sequence[float]) -> Dict[str, Any]:
    if not values:
        return {"n": 0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(arr.size),
        "min": float(arr.min()),
        "median": float(np.median(arr)),
        "max": float(arr.max()),
    }


def run_preprocessing_v2_audit(
    *,
    data_dir: Path = RAW_DATA_DIR,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    case_inventory: Optional[Path] = OUTPUTS_DIR / "audit" / "case_inventory.csv",
    out_dir: Path = DEFAULT_OUT_DIR,
    config: PreprocessConfigV2 = DEFAULT_PREPROCESS_CONFIG_V2,
    workers: int = 1,
    limit: Optional[int] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    t_start = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    expected_records = None
    if case_inventory is not None and Path(case_inventory).exists():
        from ..data.patient_splits import load_case_records_from_inventory

        expected_records = load_case_records_from_inventory(Path(case_inventory))
    manifest = load_verified_manifest_v2(manifest_path, expected_case_records=expected_records)
    case_ids = manifest_all_case_ids(manifest)
    if limit is not None:
        case_ids = case_ids[: int(limit)]
    outer_fold = manifest["patient_outer_fold"]

    jobs = [(cid, str(data_dir), config.to_dict()) for cid in case_ids]
    results: List[Dict[str, Any]] = []
    if workers and workers > 1:
        with ProcessPoolExecutor(max_workers=int(workers)) as ex:
            for i, res in enumerate(ex.map(_audit_worker, jobs), start=1):
                results.append(res)
                if verbose and (i % 10 == 0 or i == len(jobs)):
                    print(f"[preproc-audit] {i}/{len(jobs)} cases audited", flush=True)
    else:
        for i, job in enumerate(jobs, start=1):
            results.append(_audit_worker(job))
            if verbose and (i % 10 == 0 or i == len(jobs)):
                print(f"[preproc-audit] {i}/{len(jobs)} cases audited", flush=True)

    results.sort(key=lambda r: r["row"]["case_id"])
    rows = [r["row"] for r in results]
    for r in rows:
        r["outer_test_fold"] = outer_fold.get(r["patient_id"], "")

    # Case CSV (stable column order)
    lead = ["case_id", "patient_id", "outer_test_fold", "all_checks_passed"] + list(CHECK_COLUMNS)
    rest = sorted({k for r in rows for k in r} - set(lead) - {"error"})
    fieldnames = lead + rest + ["error"]
    case_csv = out_dir / "preprocessing_case_audit_v2.csv"
    with case_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})

    records_path = out_dir / "preprocessing_records_v2.jsonl"
    with records_path.open("w", encoding="utf-8") as fh:
        for r in results:
            if r["record"] is not None:
                fh.write(json.dumps(r["record"], sort_keys=True) + "\n")

    ok_rows = [r for r in rows if not r["error"]]
    check_pass_counts = {c: int(sum(1 for r in rows if r[c])) for c in CHECK_COLUMNS}
    failures = [
        {"case_id": r["case_id"], "failed_checks": [c for c in CHECK_COLUMNS if not r[c]], "error": r["error"]}
        for r in rows if not r["all_checks_passed"]
    ]
    totals = {
        code: {
            "raw": int(sum(int(r.get(f"raw_{code.lower()}", 0) or 0) for r in ok_rows)),
            "preprocessed": int(sum(int(r.get(f"pp_{code.lower()}", 0) or 0) for r in ok_rows)),
            "lost": int(sum(int(r.get(f"lost_{code.lower()}", 0) or 0) for r in ok_rows)),
        }
        for code in LABEL_CODES
    }
    min_dists = [int(r["min_label_to_crop_boundary_vox"]) for r in ok_rows if r.get("min_label_to_crop_boundary_vox") not in (None, "")]
    n_cases = len(rows)
    n_pass = int(sum(1 for r in rows if r["all_checks_passed"]))
    audit_ok = bool(n_cases > 0 and n_pass == n_cases and (limit is not None or n_cases == len(manifest_all_case_ids(manifest))))

    examples = select_roundtrip_examples(ok_rows)

    import scipy

    summary: Dict[str, Any] = {
        "audit_schema_version": AUDIT_SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "preprocessing_version": PREPROCESSING_VERSION,
        "label_schema_version": LABEL_SCHEMA_VERSION,
        "manifest_id": manifest["manifest_id"],
        "manifest_structure_sha256": manifest["manifest_structure_sha256"],
        "preprocessing_spec": preprocessing_spec_v2(config),
        "n_cases_expected": len(manifest_all_case_ids(manifest)),
        "n_cases_audited": n_cases,
        "n_cases_all_checks_passed": n_pass,
        "n_cases_with_errors": len(rows) - len(ok_rows),
        "limit": limit,
        "check_descriptions": CHECK_DESCRIPTIONS,
        "check_pass_counts": check_pass_counts,
        "failures": failures,
        "label_voxel_totals": totals,
        "n_label_voxels_outside_image_foreground": int(sum(int(r.get("label_voxels_outside_image_fg", 0) or 0) for r in ok_rows)),
        "n_cases_resampled": int(sum(1 for r in ok_rows if r.get("resampled"))),
        "native_axcodes_counts": dict(Counter(r.get("native_axcodes", "") for r in ok_rows)),
        "native_zooms_counts": dict(Counter(r.get("native_zooms_mm", "") for r in ok_rows)),
        "native_shape_counts": dict(Counter(r.get("native_shape", "") for r in ok_rows)),
        "crop_shape_stats": {ax: _summary_stats([r[f"crop_{ax}"] for r in ok_rows]) for ax in "xyz"},
        "crop_fraction_of_native": _summary_stats([r["crop_fraction_of_native"] for r in ok_rows]),
        "final_shape_counts": dict(Counter(r.get("final_shape", "") for r in ok_rows)),
        "min_label_to_crop_boundary_vox": {
            **_summary_stats(min_dists),
            "n_cases_touching_crop_boundary": int(sum(1 for d in min_dists if d == 0)),
            "n_cases_within_2_vox": int(sum(1 for d in min_dists if d <= 2)),
        },
        "image_roundtrip_max_rel_err": _summary_stats([r["image_roundtrip_max_rel_err"] for r in ok_rows]),
        "normalization_max_abs_mean": float(max([r["norm_max_abs_mean"] for r in ok_rows], default=0.0)),
        "normalization_max_abs_std_minus_1": float(max([r["norm_max_abs_std_minus_1"] for r in ok_rows], default=0.0)),
        "restored_affine_max_diff": float(max([r["restored_affine_max_diff"] for r in ok_rows], default=0.0)),
        "roundtrip_examples": examples,
        "outputs": {
            "case_csv": str(case_csv),
            "records_jsonl": str(records_path),
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "nibabel": nib.__version__,
            "scipy": scipy.__version__,
        },
        "runtime_seconds": round(time.perf_counter() - t_start, 1),
        "workers": int(workers),
        "audit_status": {
            "ok": audit_ok,
            "exit_code": 0 if audit_ok else 1,
            "failure_reasons": (
                [] if audit_ok else
                ([f"{len(failures)} case(s) failed checks"] if failures else [])
                + ([f"partial run (limit={limit})"] if limit is not None else [])
            ),
        },
    }
    summary_path = out_dir / "preprocessing_audit_summary_v2.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    summary["outputs"]["summary_json"] = str(summary_path)
    if verbose:
        print(f"[preproc-audit] {n_pass}/{n_cases} cases passed all checks; status ok={audit_ok}")
        print(f"[preproc-audit] summary: {summary_path}")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Milestone 2B.1 v2 preprocessing + restoration audit.")
    ap.add_argument("--data-dir", type=Path, default=RAW_DATA_DIR)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    ap.add_argument("--case-inventory", type=Path, default=OUTPUTS_DIR / "audit" / "case_inventory.csv")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)

    summary = run_preprocessing_v2_audit(
        data_dir=args.data_dir,
        manifest_path=args.manifest,
        case_inventory=args.case_inventory,
        out_dir=args.out_dir,
        workers=args.workers,
        limit=args.limit,
    )
    if not args.no_figures:
        from .preprocessing_v2_viz import run_preprocessing_v2_figures

        figs = run_preprocessing_v2_figures(audit_dir=args.out_dir, data_dir=args.data_dir)
        for f in figs:
            print(f"[preproc-audit] figure: {f}")
    return int(summary["audit_status"]["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
