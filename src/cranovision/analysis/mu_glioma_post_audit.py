"""
CranioVision — Isolated, Read-Only CPU Audit for the MU-Glioma-Post Kaggle Mirror.

Strictly isolated from existing BraTS-GLI 2024 data, splits, preprocessing,
and training pipelines:
  - Read-only on all MRI NIfTI files, clinical spreadsheets, and BraTS manifests.
  - Zero training, zero model inference, zero silent repair/remapping/resampling,
    zero final split creation.
  - Designed for Kaggle CPU execution with per-case JSON caching, dataset/version/
    config fingerprinting, bounded memory (single-volume streaming + explicit GC),
    progress reporting, and resumable processing.

Official References:
  - Kaggle mirror : https://www.kaggle.com/datasets/stacyvangepuram/mu-glioma-post
  - TCIA official : https://www.cancerimagingarchive.net/collection/mu-glioma-post/
  - Data paper    : https://doi.org/10.1038/s41597-025-06011-7
"""
from __future__ import annotations

import csv
import gc
import hashlib
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
from nibabel.orientations import aff2axcodes
from scipy import ndimage

MU_GLIOMA_AUDIT_SCHEMA_VERSION = "mu_glioma_post_audit_v1.0.0"

# Read-only reference snapshot of CranioVision's fixed v2 contract (verified in tests
# against src.cranovision.data.preprocessing_v2.preprocessing_spec_v2 so this audit
# module stays 100% isolated from torch/MONAI and BraTS data/training modules).
CRANIOVISION_V2_REFERENCE_CONTRACT: Dict[str, Any] = {
    "preprocessing_version": "cranovision_preproc_v2.0.0",
    "label_schema_version": "brats_gli_2024_5class_v1",
    "channel_order": ["t1n", "t1c", "t2w", "t2f"],
    "target_orientation": "RAS",
    "target_spacing_mm": [1.0, 1.0, 1.0],
    "spacing_tolerance_mm": 1e-3,
    "affine_tolerance": 1e-4,
    "min_spatial_size": [128, 128, 128],
    "pad_divisor": 32,
    "label_values": {0: "BG", 1: "NETC", 2: "SNFH", 3: "ET", 4: "RC"},
    "brats2024_reference_native_shape": "182x218x182 (MNI-152, LAS)",
}

KAGGLE_MIRROR_METADATA: Dict[str, Any] = {
    "dataset_name": "MU-Glioma-Post (Kaggle Mirror)",
    "kaggle_owner": "stacyvangepuram",
    "kaggle_slug": "mu-glioma-post",
    "kaggle_url": "https://www.kaggle.com/datasets/stacyvangepuram/mu-glioma-post",
    "official_tcia_url": "https://www.cancerimagingarchive.net/collection/mu-glioma-post/",
    "dataset_paper_doi": "https://doi.org/10.1038/s41597-025-06011-7",
    "published_patients": 203,
    "published_timepoints": 596,
    "published_official_license_note": (
        "TCIA MU-Glioma-Post collection is documented under Creative Commons Attribution "
        "(CC BY 4.0) on TCIA; Kaggle mirror license/version must be verified against the "
        "attached Kaggle dataset metadata when available."
    ),
    "documented_labels": {
        "0": "BG (Background)",
        "1": "NETC (Non-Enhancing Tumor Core)",
        "2": "SNFH (Surrounding Non-Enhancing FLAIR Hyperintensity)",
        "3": "ET (Enhancing Tissue)",
        "4": "RC (Resection Cavity)",
    },
}

REQUIRED_ROLES: Tuple[str, ...] = ("t1n", "t1c", "t2w", "t2f", "seg")
MRI_MODALITIES: Tuple[str, ...] = ("t1n", "t1c", "t2w", "t2f")
EXPECTED_LABELS: Tuple[int, ...] = (0, 1, 2, 3, 4)
FOREGROUND_LABELS: Tuple[int, ...] = (1, 2, 3, 4)
LABEL_CODES: Dict[int, str] = {0: "BG", 1: "NETC", 2: "SNFH", 3: "ET", 4: "RC"}

PATIENT_DIR_RE = re.compile(r"^PatientID_(.+)$", re.IGNORECASE)
TIMEPOINT_DIR_RE = re.compile(r"^Timepoint_(.+)$", re.IGNORECASE)

# Explicit, transparent filename role patterns (supports MU-Glioma-Post TCIA names
# like *_brain_t1n.nii.gz / *_tumorMask.nii.gz as well as BraTS-style names).
ROLE_PATTERNS: Dict[str, Tuple[re.Pattern[str], ...]] = {
    "seg": (
        re.compile(r"(?:^|[_\-])(tumormask|tumor_mask|seg|segmentation|mask)(?:$|[_\-\.])", re.IGNORECASE),
    ),
    "t1c": (
        re.compile(r"(?:^|[_\-])(t1c|t1ce|t1gd|t1_c|t1_ce|t1_gd|t1post|t1_post)(?:$|[_\-\.])", re.IGNORECASE),
    ),
    "t1n": (
        re.compile(r"(?:^|[_\-])(t1n|t1w|t1|t1_n|t1pre|t1_pre)(?:$|[_\-\.])", re.IGNORECASE),
    ),
    "t2f": (
        re.compile(r"(?:^|[_\-])(t2f|t2_f|t2flair|t2_flair|flair)(?:$|[_\-\.])", re.IGNORECASE),
    ),
    "t2w": (
        re.compile(r"(?:^|[_\-])(t2w|t2|t2_w)(?:$|[_\-\.])", re.IGNORECASE),
    ),
}

SPREADSHEET_SUFFIXES = {".csv", ".tsv", ".xlsx", ".xls"}


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path, chunk_bytes: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _strip_nifti_suffix(name: str) -> Optional[str]:
    low = name.lower()
    if low.endswith(".nii.gz"):
        return name[:-7]
    if low.endswith(".nii"):
        return name[:-4]
    return None


def classify_mu_nifti_role(filename: str) -> Optional[str]:
    """Classify a NIfTI filename into one of ('t1n', 't1c', 't2w', 't2f', 'seg') or None."""
    stem = _strip_nifti_suffix(filename)
    if stem is None:
        return None
    # Check seg, t1c, t2f before t1n/t2w so 't1c' never matches 't1' and 't2f' never matches 't2'
    for role in ("seg", "t1c", "t2f", "t1n", "t2w"):
        for pat in ROLE_PATTERNS[role]:
            if pat.search(stem):
                return role
    return None


def _natural_sort_key(text: str) -> Tuple[Any, ...]:
    parts = re.split(r"(\d+)", str(text))
    return tuple(int(p) if p.isdigit() else p.lower() for p in parts)


# ══════════════════════════════════════════════════════════════════════════════
# AUTO-DISCOVERY OF NESTED PatientID_*/Timepoint_* HIERARCHY
# ══════════════════════════════════════════════════════════════════════════════


def discover_mu_glioma_post_root(
    explicit_root: Optional[Path] = None,
    *,
    search_roots: Sequence[Path] = (
        Path("/kaggle/input/mu-glioma-post"),
        Path("/kaggle/input/datasets/stacyvangepuram/mu-glioma-post"),
        Path("/kaggle/input"),
    ),
    max_depth: int = 5,
) -> Dict[str, Any]:
    """
    Automatically locate the directory containing nested ``PatientID_*/Timepoint_*``
    folders, plus any attached clinical spreadsheets or Kaggle metadata files.
    """
    candidates: List[Path] = []
    if explicit_root is not None:
        candidates.append(Path(explicit_root))
    else:
        for sr in search_roots:
            p = Path(sr)
            if p.is_dir():
                candidates.append(p)

    best_root: Optional[Path] = None
    best_patient_count = 0
    best_timepoint_count = 0
    scanned_dirs: List[str] = []

    def _walk_find(cur: Path, depth: int) -> None:
        nonlocal best_root, best_patient_count, best_timepoint_count
        if depth > max_depth or not cur.is_dir():
            return
        scanned_dirs.append(str(cur))
        try:
            children = [c for c in cur.iterdir() if c.is_dir()]
        except OSError:
            return
        pt_dirs = [c for c in children if PATIENT_DIR_RE.match(c.name)]
        if pt_dirs:
            tp_cnt = 0
            for pd in pt_dirs:
                try:
                    tp_cnt += sum(1 for sub in pd.iterdir() if sub.is_dir() and TIMEPOINT_DIR_RE.match(sub.name))
                except OSError:
                    pass
            if len(pt_dirs) > best_patient_count or (
                len(pt_dirs) == best_patient_count and tp_cnt > best_timepoint_count
            ):
                best_root = cur
                best_patient_count = len(pt_dirs)
                best_timepoint_count = tp_cnt
            return
        for c in sorted(children, key=lambda x: x.name):
            _walk_find(c, depth + 1)

    for cand in candidates:
        _walk_find(cand, 0)

    if best_root is None:
        raise FileNotFoundError(
            "Could not locate any directory containing nested PatientID_*/Timepoint_* folders "
            f"under {[str(c) for c in candidates]}."
        )

    # Search best_root and up to 2 ancestor levels (within Kaggle input / explicit root) for
    # optional clinical spreadsheets and dataset metadata files.
    ancestor_limit = Path(explicit_root).resolve() if explicit_root is not None else Path("/kaggle/input")
    meta_search_roots: List[Path] = [best_root.resolve()]
    for parent in best_root.resolve().parents:
        if parent == ancestor_limit or ancestor_limit in parent.parents or parent == best_root.resolve().parent:
            meta_search_roots.append(parent)
        if len(meta_search_roots) >= 3:
            break

    spreadsheets: List[Dict[str, Any]] = []
    seen_ss: set[str] = set()
    kaggle_meta_files: List[str] = []
    for root in meta_search_roots:
        if not root.is_dir():
            continue
        for item in sorted(root.iterdir(), key=lambda x: x.name):
            if item.is_file():
                low = item.name.lower()
                if item.suffix.lower() in SPREADSHEET_SUFFIXES and str(item.resolve()) not in seen_ss:
                    seen_ss.add(str(item.resolve()))
                    spreadsheets.append(
                        {
                            "filename": item.name,
                            "path": str(item.resolve()),
                            "bytes": int(item.stat().st_size),
                            "suffix": item.suffix.lower(),
                        }
                    )
                if low in {"dataset-metadata.json", "datapackage.json", "readme.md", "license", "license.txt"}:
                    kaggle_meta_files.append(str(item.resolve()))

    return {
        "dataset_root": str(best_root.resolve()),
        "detected_patient_dirs": best_patient_count,
        "detected_timepoint_dirs": best_timepoint_count,
        "clinical_spreadsheets": spreadsheets,
        "attached_metadata_files": sorted(set(kaggle_meta_files)),
    }


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 1: PROVENANCE & AUTHENTICITY
# ══════════════════════════════════════════════════════════════════════════════


def _parse_official_manifest(manifest_path: Path) -> Dict[str, str]:
    """
    Parse an optional user-supplied official manifest/checksum file.
    Supports:
      - JSON dict {relative_or_filename: sha256_or_md5} or {"files": [{"path": ..., "sha256": ...}]}
      - CSV/TSV with columns ('path'/'filename', 'sha256'/'md5')
      - Standard sha256sum / md5sum text lines ("<hex>  <path>")
    """
    p = Path(manifest_path)
    text = p.read_text(encoding="utf-8", errors="replace").strip()
    out: Dict[str, str] = {}
    if p.suffix.lower() == ".json":
        obj = json.loads(text)
        if isinstance(obj, dict) and isinstance(obj.get("files"), list):
            for row in obj["files"]:
                k = row.get("path") or row.get("filename")
                v = row.get("sha256") or row.get("md5")
                if k and v:
                    out[str(k).replace("\\", "/")] = str(v).strip().lower()
        elif isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(v, str) and re.fullmatch(r"[0-9a-fA-F]{32}|[0-9a-fA-F]{64}", v.strip()):
                    out[str(k).replace("\\", "/")] = v.strip().lower()
        return out
    if p.suffix.lower() in {".csv", ".tsv"}:
        delim = "\t" if p.suffix.lower() == ".tsv" else ","
        reader = csv.DictReader(text.splitlines(), delimiter=delim)
        for row in reader:
            k = row.get("path") or row.get("filename") or row.get("file")
            v = row.get("sha256") or row.get("md5") or row.get("checksum")
            if k and v:
                out[str(k).replace("\\", "/")] = str(v).strip().lower()
        return out
    for line in text.splitlines():
        m = re.match(r"^\s*([0-9a-fA-F]{32}|[0-9a-fA-F]{64})\s+\*?(.+?)\s*$", line)
        if m:
            out[m.group(2).replace("\\", "/")] = m.group(1).lower()
    return out


def collect_mu_glioma_provenance(
    discovery: Mapping[str, Any],
    *,
    kaggle_version_hint: Optional[str] = None,
    official_manifest_path: Optional[Path] = None,
    official_manifest_source: Optional[str] = None,
    official_manifest_release_id: Optional[str] = None,
    compute_official_checksum_comparison: bool = True,
) -> Dict[str, Any]:
    """
    Stage 1: Record Kaggle mirror metadata, official TCIA/paper references,
    license metadata, and optional supplied-reference checksum comparison.

    Strict verification discipline:
      - Never infers official authenticity from filenames, folder counts, or
        self-generated hashes alone.
      - Always counts total files under ``dataset_root`` and reports checked,
        matched, missing, mismatched, and uncovered files.
      - A matching subset reports ``partial_manifest_match`` and NEVER claims
        full-dataset official equivalence.
      - Even a 100% file-coverage match is labeled ``complete_supplied_manifest_match``
        and explicitly distinguishes matching a user-supplied reference from
        independently established official TCIA authority.
    """
    dataset_root = Path(discovery["dataset_root"]).resolve()
    attached_meta: Dict[str, Any] = {}
    for mf in discovery.get("attached_metadata_files", []):
        mp = Path(mf)
        if mp.suffix.lower() == ".json":
            try:
                attached_meta[mp.name] = json.loads(mp.read_text(encoding="utf-8", errors="replace"))
            except Exception as exc:
                attached_meta[mp.name] = {"read_error": str(exc)}
        else:
            try:
                attached_meta[mp.name] = mp.read_text(encoding="utf-8", errors="replace")[:1000]
            except Exception as exc:
                attached_meta[mp.name] = {"read_error": str(exc)}

    kaggle_runtime_env = {
        k: os.environ.get(k)
        for k in ("KAGGLE_KERNEL_RUN_TYPE", "KAGGLE_DATA_PROXY_URL", "KAGGLE_URL_BASE")
        if os.environ.get(k) is not None
    }

    # Enumerate all actual files under dataset_root so partial manifests can never masquerade as full coverage
    dataset_relpaths = sorted(
        str(p.relative_to(dataset_root)).replace("\\", "/")
        for p in dataset_root.rglob("*")
        if p.is_file()
    )
    dataset_relpath_set = set(dataset_relpaths)
    total_dataset_files = len(dataset_relpaths)

    provenance_status = "official_equivalence_unverified"
    official_comparison: Dict[str, Any] = {
        "official_manifest_supplied": False,
        "official_manifest_path": None,
        "manifest_sha256": None,
        "manifest_source": official_manifest_source or "unavailable",
        "manifest_release_identity": official_manifest_release_id or "unavailable",
        "manifest_entry_count": 0,
        "total_dataset_files": total_dataset_files,
        "checked_files": 0,
        "matched_files": 0,
        "mismatched_count": 0,
        "mismatched_files": [],
        "missing_count": 0,
        "missing_files": [],
        "uncovered_count": total_dataset_files,
        "uncovered_files": dataset_relpaths[:50],
        "coverage_pct": 0.0,
        "status": "official_equivalence_unverified",
        "authority_disclaimer": (
            "Matching a supplied reference manifest confirms byte equality against that specific "
            "supplied file only; independent official TCIA authority depends on external provenance "
            "of the manifest itself and is not established by this script."
        ),
        "reason": (
            "No reference manifest/checksum file was supplied for comparison. "
            "Self-generated hashes establish reproducibility of this Kaggle mirror snapshot only, "
            "NOT official TCIA equivalence or authenticity. Filenames and folder counts cannot "
            "establish official equivalence."
        ),
    }

    if official_manifest_path is not None and Path(official_manifest_path).is_file():
        mpath = Path(official_manifest_path).resolve()
        manifest_sha256 = _sha256_file(mpath)
        manifest_entries = _parse_official_manifest(mpath)
        official_comparison["official_manifest_supplied"] = True
        official_comparison["official_manifest_path"] = str(mpath)
        official_comparison["manifest_sha256"] = manifest_sha256
        official_comparison["manifest_source"] = official_manifest_source or "user_supplied_source_unverified"
        official_comparison["manifest_release_identity"] = official_manifest_release_id or "unspecified_release"
        official_comparison["manifest_entry_count"] = len(manifest_entries)

        if not manifest_entries:
            provenance_status = "official_equivalence_unverified"
            official_comparison["status"] = "official_equivalence_unverified"
            official_comparison["reason"] = "Supplied manifest contained 0 parseable checksum entries."
        elif compute_official_checksum_comparison:
            matched = 0
            checked = 0
            mismatched: List[str] = []
            missing: List[str] = []
            manifest_keys_norm: set[str] = set()
            for rel_key, expected_hex in manifest_entries.items():
                norm_key = rel_key.lstrip("./")
                manifest_keys_norm.add(norm_key)
                fp = dataset_root / norm_key
                if not fp.is_file():
                    missing.append(norm_key)
                    continue
                checked += 1
                algo = "md5" if len(expected_hex) == 32 else "sha256"
                h = hashlib.new(algo)
                with fp.open("rb") as f:
                    while True:
                        chunk = f.read(1 << 20)
                        if not chunk:
                            break
                        h.update(chunk)
                if h.hexdigest().lower() == expected_hex:
                    matched += 1
                else:
                    mismatched.append(norm_key)

            uncovered = sorted(dataset_relpath_set - manifest_keys_norm)
            coverage_pct = round(100.0 * matched / max(1, total_dataset_files), 2)
            official_comparison.update(
                {
                    "checked_files": checked,
                    "matched_files": matched,
                    "mismatched_files": mismatched[:50],
                    "mismatched_count": len(mismatched),
                    "missing_files": missing[:50],
                    "missing_count": len(missing),
                    "uncovered_files": uncovered[:50],
                    "uncovered_count": len(uncovered),
                    "coverage_pct": coverage_pct,
                }
            )
            if len(mismatched) > 0 or len(missing) > 0:
                provenance_status = "manifest_mismatch_detected"
                official_comparison["status"] = provenance_status
                official_comparison["reason"] = (
                    f"Supplied-reference mismatch: checked={checked}/{total_dataset_files}, "
                    f"matched={matched}, mismatched={len(mismatched)}, missing={len(missing)}, "
                    f"uncovered={len(uncovered)}."
                )
            elif len(uncovered) > 0 or total_dataset_files == 0:
                provenance_status = "partial_manifest_match"
                official_comparison["status"] = provenance_status
                official_comparison["reason"] = (
                    f"Partial manifest match only: {matched}/{total_dataset_files} dataset files "
                    f"({coverage_pct:.2f}%) matched the supplied manifest; {len(uncovered)} dataset files "
                    "are NOT covered by the manifest and remain unverified. Do NOT treat this as "
                    "full-dataset official equivalence."
                )
            else:
                provenance_status = "complete_supplied_manifest_match"
                official_comparison["status"] = provenance_status
                official_comparison["reason"] = (
                    f"All {matched}/{total_dataset_files} dataset files (100% coverage, 0 missing, "
                    "0 mismatched, 0 uncovered) matched the supplied reference manifest. Note: this "
                    "establishes match against the supplied reference only; independent official TCIA "
                    "authority depends on verifying the manifest's external provenance."
                )

    label_map = {
        "official_equivalence_unverified": "official equivalence unverified",
        "manifest_mismatch_detected": "supplied-reference manifest mismatch detected",
        "partial_manifest_match": "partial manifest match (uncovered files unverified; NOT full-dataset official equivalence)",
        "complete_supplied_manifest_match": "complete match against supplied reference manifest (authority depends on manifest source)",
    }

    return {
        "audit_schema_version": MU_GLIOMA_AUDIT_SCHEMA_VERSION,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "mirror_metadata": dict(KAGGLE_MIRROR_METADATA),
        "kaggle_version_hint": kaggle_version_hint or "unavailable_in_runtime_metadata",
        "kaggle_runtime_env": kaggle_runtime_env,
        "dataset_root": str(dataset_root),
        "attached_metadata_files_parsed": attached_meta,
        "provenance_status": provenance_status,
        "official_equivalence_label": label_map[provenance_status],
        "self_hash_disclaimer": (
            "Self-generated file and content hashes establish snapshot reproducibility only; "
            "they do not verify official TCIA provenance or authenticity."
        ),
        "official_comparison": official_comparison,
    }


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 2: COMPLETE INVENTORY
# ══════════════════════════════════════════════════════════════════════════════


def _summarize_clinical_spreadsheet(path: Path) -> Dict[str, Any]:
    """Read header/row count only from an optional clinical spreadsheet (never dumps patient rows)."""
    info: Dict[str, Any] = {
        "filename": path.name,
        "path": str(path.resolve()),
        "bytes": int(path.stat().st_size),
        "readable": False,
        "n_rows": None,
        "n_columns": None,
        "column_names": [],
        "error": None,
    }
    try:
        suf = path.suffix.lower()
        if suf in {".csv", ".tsv"}:
            delim = "\t" if suf == ".tsv" else ","
            with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
                reader = csv.reader(f, delimiter=delim)
                header = next(reader, [])
                n_rows = sum(1 for _ in reader)
            info["readable"] = True
            info["n_rows"] = int(n_rows)
            info["n_columns"] = len(header)
            info["column_names"] = [str(c).strip() for c in header]
        elif suf in {".xlsx", ".xls"}:
            import pandas as pd

            xl = pd.ExcelFile(path)
            sheets = {}
            total_rows = 0
            first_cols: List[str] = []
            for sname in xl.sheet_names:
                df = xl.parse(sname)
                sheets[str(sname)] = {"n_rows": int(len(df)), "n_columns": int(len(df.columns))}
                total_rows += int(len(df))
                if not first_cols:
                    first_cols = [str(c).strip() for c in df.columns]
            info["readable"] = True
            info["n_rows"] = total_rows
            info["n_columns"] = len(first_cols)
            info["column_names"] = first_cols
            info["sheets"] = sheets
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def inventory_mu_glioma_post_dataset(discovery: Mapping[str, Any]) -> Dict[str, Any]:
    """
    Stage 2: Complete filesystem inventory of PatientID_*/Timepoint_* hierarchy,
    modalities, masks, missing/extra files, storage, clinical spreadsheets, and
    comparison against published 203 patients / 596 timepoints.
    """
    root = Path(discovery["dataset_root"])
    unexpected_root_dirs: List[str] = []
    unexpected_root_files: List[str] = []
    unexpected_patient_subdirs: List[str] = []
    unexpected_patient_files: List[str] = []

    patient_dirs: List[Path] = []
    for item in sorted(root.iterdir(), key=lambda x: _natural_sort_key(x.name)):
        if item.is_dir():
            if PATIENT_DIR_RE.match(item.name):
                patient_dirs.append(item)
            else:
                unexpected_root_dirs.append(item.name)
        elif item.is_file():
            if item.suffix.lower() not in SPREADSHEET_SUFFIXES:
                unexpected_root_files.append(item.name)

    cases: List[Dict[str, Any]] = []
    patient_visit_counts: Dict[str, int] = {}
    role_counts: Counter[str] = Counter()
    total_nifti_bytes = 0
    total_all_bytes = 0
    missing_role_counts: Counter[str] = Counter()
    duplicate_role_cases: List[str] = []
    extra_files_total = 0

    for pdir in patient_dirs:
        pid = pdir.name
        tp_dirs: List[Path] = []
        for sub in sorted(pdir.iterdir(), key=lambda x: _natural_sort_key(x.name)):
            if sub.is_dir():
                if TIMEPOINT_DIR_RE.match(sub.name):
                    tp_dirs.append(sub)
                else:
                    unexpected_patient_subdirs.append(f"{pid}/{sub.name}")
            elif sub.is_file():
                unexpected_patient_files.append(f"{pid}/{sub.name}")
                total_all_bytes += int(sub.stat().st_size)

        patient_visit_counts[pid] = len(tp_dirs)
        for tdir in tp_dirs:
            tid = tdir.name
            case_key = f"{pid}/{tid}"
            role_matches: Dict[str, List[Path]] = {r: [] for r in REQUIRED_ROLES}
            extra_files: List[str] = []
            case_bytes = 0

            for f in sorted(tdir.rglob("*"), key=lambda x: str(x)):
                if not f.is_file():
                    continue
                fbytes = int(f.stat().st_size)
                case_bytes += fbytes
                total_all_bytes += fbytes
                role = classify_mu_nifti_role(f.name)
                if role is not None:
                    role_matches[role].append(f)
                    total_nifti_bytes += fbytes
                else:
                    extra_files.append(str(f.relative_to(tdir)).replace("\\", "/"))

            missing_roles = [r for r in REQUIRED_ROLES if len(role_matches[r]) == 0]
            dup_roles = {r: [p.name for p in role_matches[r]] for r in REQUIRED_ROLES if len(role_matches[r]) > 1}
            for r in REQUIRED_ROLES:
                if len(role_matches[r]) >= 1:
                    role_counts[r] += 1
            for r in missing_roles:
                missing_role_counts[r] += 1
            if dup_roles:
                duplicate_role_cases.append(case_key)
            extra_files_total += len(extra_files)

            files_selected: Dict[str, Optional[str]] = {}
            file_stats: Dict[str, Dict[str, Any]] = {}
            for r in REQUIRED_ROLES:
                if len(role_matches[r]) == 1:
                    fp = role_matches[r][0]
                    st = fp.stat()
                    files_selected[r] = str(fp.resolve())
                    file_stats[r] = {
                        "relpath": str(fp.relative_to(root)).replace("\\", "/"),
                        "bytes": int(st.st_size),
                        "mtime_ns": int(st.st_mtime_ns),
                    }
                else:
                    files_selected[r] = None

            is_complete_5file = (len(missing_roles) == 0) and (len(dup_roles) == 0)
            cases.append(
                {
                    "case_key": case_key,
                    "patient_id": pid,
                    "timepoint_id": tid,
                    "case_dir": str(tdir.resolve()),
                    "files": files_selected,
                    "file_stats": file_stats,
                    "missing_roles": missing_roles,
                    "duplicate_roles": dup_roles,
                    "extra_files": extra_files,
                    "is_complete_5file": is_complete_5file,
                    "case_bytes": case_bytes,
                }
            )

    n_patients = len(patient_dirs)
    n_timepoints = len(cases)
    n_complete = sum(1 for c in cases if c["is_complete_5file"])
    n_incomplete = n_timepoints - n_complete

    pub_p = int(KAGGLE_MIRROR_METADATA["published_patients"])
    pub_tp = int(KAGGLE_MIRROR_METADATA["published_timepoints"])
    count_discrepancy_notes: List[str] = []
    if n_patients != pub_p:
        count_discrepancy_notes.append(
            f"Observed {n_patients} PatientID_* directories vs. published {pub_p} patients "
            f"(delta {n_patients - pub_p:+d}); could reflect mirror subsetting, curation version "
            "differences, or naming variations — counts are reported as observed, never forced."
        )
    if n_timepoints != pub_tp:
        count_discrepancy_notes.append(
            f"Observed {n_timepoints} Timepoint_* directories vs. published {pub_tp} timepoints "
            f"(delta {n_timepoints - pub_tp:+d}); note that TCIA metadata/clinical tables and "
            "imaging releases can differ slightly across curation revisions or incomplete visits."
        )
    if not count_discrepancy_notes:
        count_discrepancy_notes.append(
            f"Observed folder counts ({n_patients} patients, {n_timepoints} timepoints) match the "
            f"published counts ({pub_p} patients, {pub_tp} timepoints). Matching counts alone do NOT "
            "verify official TCIA checksum equivalence."
        )

    clinical_summaries = [_summarize_clinical_spreadsheet(Path(s["path"])) for s in discovery.get("clinical_spreadsheets", [])]
    has_clinical = len(clinical_summaries) > 0
    cannot_assess_without_clinical = [] if has_clinical else [
        "Patient demographics (age, sex, race/ethnicity) and subgroup balance",
        "Histopathology, WHO tumor grade, and molecular markers (IDH, MGMT, 1p/19q, ATRX, TERT)",
        "Treatment history (resection extent, radiation, temozolomide, steroid timing)",
        "Clinical progression vs. radiation necrosis / pseudoprogression ground-truth labels",
        "Survival / follow-up outcomes and calendar intervals between longitudinal Timepoint_* scans",
        "Cross-study patient-ID linkage tables to rule out overlap with BraTS-GLI 2024",
    ]

    # Deterministic inventory fingerprint for caching
    sig_rows = [
        f"{c['case_key']}|{c['is_complete_5file']}|"
        + "|".join(f"{r}:{c['file_stats'].get(r, {}).get('bytes', -1)}:{c['file_stats'].get(r, {}).get('mtime_ns', -1)}" for r in REQUIRED_ROLES)
        for c in cases
    ]
    inventory_fingerprint = _sha256_text(f"{MU_GLIOMA_AUDIT_SCHEMA_VERSION}\n" + "\n".join(sig_rows))

    return {
        "dataset_root": str(root.resolve()),
        "inventory_fingerprint": inventory_fingerprint,
        "counts": {
            "n_patient_folders": n_patients,
            "n_timepoint_folders": n_timepoints,
            "n_complete_5file_cases": n_complete,
            "n_incomplete_cases": n_incomplete,
            "n_cases_with_duplicate_roles": len(duplicate_role_cases),
            "n_extra_files_in_timepoints": extra_files_total,
            "role_present_counts": {r: int(role_counts[r]) for r in REQUIRED_ROLES},
            "role_missing_counts": {r: int(missing_role_counts[r]) for r in REQUIRED_ROLES},
            "total_nifti_bytes": total_nifti_bytes,
            "total_nifti_gb": round(total_nifti_bytes / (1024.0**3), 4),
            "total_all_bytes": total_all_bytes,
            "total_all_gb": round(total_all_bytes / (1024.0**3), 4),
        },
        "published_comparison": {
            "published_patients": pub_p,
            "published_timepoints": pub_tp,
            "observed_patients": n_patients,
            "observed_timepoints": n_timepoints,
            "patient_delta": n_patients - pub_p,
            "timepoint_delta": n_timepoints - pub_tp,
            "notes": count_discrepancy_notes,
        },
        "unexpected_structure": {
            "unexpected_root_dirs": unexpected_root_dirs,
            "unexpected_root_files": unexpected_root_files,
            "unexpected_patient_subdirs": unexpected_patient_subdirs,
            "unexpected_patient_files": unexpected_patient_files,
            "duplicate_role_cases": duplicate_role_cases,
        },
        "clinical_spreadsheets": {
            "present": has_clinical,
            "count": len(clinical_summaries),
            "files": clinical_summaries,
            "cannot_assess_without_clinical_spreadsheets": cannot_assess_without_clinical,
        },
        "patient_visit_counts": patient_visit_counts,
        "cases": cases,
    }


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 3 & 4: PER-CASE FILE/GEOMETRY/LABEL/FINGERPRINT AUDIT (RESUMABLE CACHE)
# ══════════════════════════════════════════════════════════════════════════════


def _compression_independent_array_sha256(arr: np.ndarray, *, target_dtype: str) -> str:
    """Hash canonical little-endian voxel array + shape + dtype (independent of gzip headers/level)."""
    canon = np.ascontiguousarray(arr.astype(np.dtype(target_dtype).newbyteorder("<"), copy=False))
    h = hashlib.sha256()
    h.update(f"{canon.dtype.str}|{canon.shape}|".encode("utf-8"))
    h.update(memoryview(canon).cast("B"))
    return h.hexdigest()


def _compute_lowres_perceptual_signature(vol: np.ndarray, grid: int = 8) -> Optional[List[float]]:
    """
    Compute a compact, compression-independent 3D perceptual vector (grid^3 = 512 floats)
    over the nonzero foreground bounding box for near-duplicate candidate flagging.
    """
    nz = vol != 0
    if not np.any(nz):
        return None
    coords = np.argwhere(nz)
    lo = coords.min(axis=0)
    hi = coords.max(axis=0) + 1
    sub = vol[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]].astype(np.float32, copy=False)
    xs = np.array_split(np.arange(sub.shape[0]), grid)
    ys = np.array_split(np.arange(sub.shape[1]), grid)
    zs = np.array_split(np.arange(sub.shape[2]), grid)
    vec = np.zeros((grid, grid, grid), dtype=np.float32)
    for ix, rx in enumerate(xs):
        if len(rx) == 0:
            continue
        sx = sub[rx[0] : rx[-1] + 1]
        for iy, ry in enumerate(ys):
            if len(ry) == 0:
                continue
            sxy = sx[:, ry[0] : ry[-1] + 1]
            for iz, rz in enumerate(zs):
                if len(rz) == 0:
                    continue
                vec[ix, iy, iz] = float(np.mean(sxy[:, :, rz[0] : rz[-1] + 1]))
    flat = vec.ravel().astype(np.float64)
    flat -= np.mean(flat)
    norm = float(np.linalg.norm(flat))
    if norm <= 1e-12:
        return None
    flat /= norm
    return [round(float(v), 5) for v in flat]


def _inspect_nifti_header(img: nib.Nifti1Image) -> Dict[str, Any]:
    hdr = img.header
    shape = [int(x) for x in img.shape]
    zooms = [round(float(z), 6) for z in hdr.get_zooms()[:3]]
    aff = np.asarray(img.affine, dtype=np.float64)
    finite_aff = bool(np.all(np.isfinite(aff)))
    det = float(np.linalg.det(aff[:3, :3])) if finite_aff and aff.shape == (4, 4) else 0.0
    axcodes = "".join(aff2axcodes(aff)) if finite_aff and abs(det) > 1e-12 else "INVALID"

    qform, qcode = img.get_qform(coded=True)
    sform, scode = img.get_sform(coded=True)
    qcode_i = int(qcode)
    scode_i = int(scode)
    max_sq_diff: Optional[float] = None
    if qcode_i > 0 and scode_i > 0 and qform is not None and sform is not None:
        max_sq_diff = round(float(np.max(np.abs(np.asarray(sform, dtype=np.float64) - np.asarray(qform, dtype=np.float64)))), 6)

    # Check affine obliquity (max off-axis ratio after column normalization)
    oblique_max_off_axis = 0.0
    if finite_aff and aff.shape == (4, 4):
        rot = aff[:3, :3]
        col_norms = np.linalg.norm(rot, axis=0)
        if np.all(col_norms > 1e-12):
            u = np.abs(rot / col_norms[None, :])
            # Each column's dominant entry should be ~1.0 for axis-aligned affines
            oblique_max_off_axis = round(float(1.0 - np.min(np.max(u, axis=0))), 6)

    return {
        "ndim": len(shape),
        "shape": shape,
        "spacing_mm": zooms,
        "axcodes": axcodes,
        "dtype": str(hdr.get_data_dtype()),
        "qform_code": qcode_i,
        "sform_code": scode_i,
        "max_abs_sform_qform_diff": max_sq_diff,
        "affine_finite": finite_aff,
        "affine_det": round(det, 6),
        "oblique_max_off_axis": oblique_max_off_axis,
        "affine_flat": [round(float(v), 6) for v in aff.ravel()] if finite_aff else None,
    }


def audit_single_mu_case(
    case_entry: Mapping[str, Any],
    *,
    compute_raw_file_sha256: bool = True,
    compute_perceptual_sig: bool = True,
    spacing_tol_mm: float = 1e-3,
    affine_tol: float = 1e-4,
    sform_qform_tol: float = 1e-3,
) -> Dict[str, Any]:
    """
    Read every NIfTI in a single MU-Glioma-Post timepoint folder on CPU with bounded memory.
    Never modifies, repairs, remaps, resamples, or drops data.
    """
    case_key = str(case_entry["case_key"])
    issues: List[str] = []
    if not case_entry["is_complete_5file"]:
        if case_entry["missing_roles"]:
            issues.append(f"missing_roles:{','.join(case_entry['missing_roles'])}")
        if case_entry["duplicate_roles"]:
            issues.append(f"duplicate_roles:{','.join(sorted(case_entry['duplicate_roles']))}")

    role_headers: Dict[str, Any] = {}
    role_affines: Dict[str, np.ndarray] = {}
    modality_stats: Dict[str, Any] = {}
    content_hashes: Dict[str, Optional[str]] = {}
    raw_file_hashes: Dict[str, Optional[str]] = {}
    t1c_sig: Optional[List[float]] = None

    any_mri_nonzero: Optional[np.ndarray] = None
    all_mri_shape: Optional[Tuple[int, ...]] = None
    mri_shapes_consistent = True

    # 1. Stream MRI modalities one at a time
    for mod in MRI_MODALITIES:
        fpath_str = case_entry["files"].get(mod)
        if not fpath_str:
            modality_stats[mod] = {"present": False, "readable": False}
            continue
        fp = Path(fpath_str)
        if compute_raw_file_sha256:
            raw_file_hashes[mod] = _sha256_file(fp)
        try:
            img = nib.load(str(fp))
            hinfo = _inspect_nifti_header(img)
            role_headers[mod] = hinfo
            role_affines[mod] = np.asarray(img.affine, dtype=np.float64)

            if hinfo["ndim"] != 3:
                issues.append(f"{mod}:non_3d_ndim_{hinfo['ndim']}")
            if not hinfo["affine_finite"] or abs(hinfo["affine_det"]) <= 1e-12:
                issues.append(f"{mod}:invalid_affine")
            if hinfo["qform_code"] == 0 and hinfo["sform_code"] == 0:
                issues.append(f"{mod}:both_qform_and_sform_zero")
            if hinfo["max_abs_sform_qform_diff"] is not None and hinfo["max_abs_sform_qform_diff"] > sform_qform_tol:
                issues.append(f"{mod}:sform_qform_mismatch_{hinfo['max_abs_sform_qform_diff']}")
            if hinfo["oblique_max_off_axis"] > 1e-3:
                issues.append(f"{mod}:oblique_affine_{hinfo['oblique_max_off_axis']}")

            arr = np.asarray(img.dataobj, dtype=np.float32)
            n_nan = int(np.isnan(arr).sum())
            n_inf = int(np.isinf(arr).sum())
            if n_nan > 0:
                issues.append(f"{mod}:nan_voxels_{n_nan}")
            if n_inf > 0:
                issues.append(f"{mod}:inf_voxels_{n_inf}")

            finite_mask = np.isfinite(arr)
            finite_vals = arr[finite_mask]
            if finite_vals.size == 0:
                issues.append(f"{mod}:no_finite_voxels")
                modality_stats[mod] = {"present": True, "readable": True, "n_nan": n_nan, "n_inf": n_inf, "is_empty": True, "is_constant": True}
                del arr, finite_mask, finite_vals
                continue

            vmin = float(finite_vals.min())
            vmax = float(finite_vals.max())
            is_constant = bool((vmax - vmin) <= 1e-12)
            nz_mask = finite_mask & (arr != 0.0)
            n_nz = int(nz_mask.sum())
            is_empty = n_nz == 0
            n_neg = int((finite_vals < 0.0).sum())
            nz_frac = float(n_nz / max(1, arr.size))

            if is_empty:
                issues.append(f"{mod}:empty_all_zero")
            elif is_constant:
                issues.append(f"{mod}:constant_volume")
            if n_neg > 0:
                issues.append(f"{mod}:negative_voxels_{n_neg}")

            if n_nz > 0:
                nz_vals = arr[nz_mask].astype(np.float64, copy=False)
                p01, p50, p99, p995 = [float(q) for q in np.percentile(nz_vals, [1.0, 50.0, 99.0, 99.5])]
                mean_nz = float(nz_vals.mean())
                std_nz = float(nz_vals.std())
                max_to_p995 = float(vmax / p995) if p995 > 1e-8 else None
                del nz_vals
            else:
                p01 = p50 = p99 = p995 = mean_nz = std_nz = 0.0
                max_to_p995 = None

            if max_to_p995 is not None and max_to_p995 > 10.0:
                issues.append(f"{mod}:extreme_intensity_tail_ratio_{max_to_p995:.2f}")
            if not is_empty and nz_frac < 0.01:
                issues.append(f"{mod}:suspiciously_low_nonzero_frac_{nz_frac:.4f}")
            if nz_frac > 0.55:
                issues.append(f"{mod}:high_nonzero_frac_possible_unstripped_{nz_frac:.3f}")

            modality_stats[mod] = {
                "present": True,
                "readable": True,
                "n_nan": n_nan,
                "n_inf": n_inf,
                "is_empty": is_empty,
                "is_constant": is_constant,
                "n_negative_voxels": n_neg,
                "nonzero_voxels": n_nz,
                "nonzero_fraction": round(nz_frac, 6),
                "min": round(vmin, 6),
                "max": round(vmax, 6),
                "mean_nz": round(mean_nz, 6),
                "std_nz": round(std_nz, 6),
                "p01_nz": round(p01, 6),
                "p50_nz": round(p50, 6),
                "p99_nz": round(p99, 6),
                "p995_nz": round(p995, 6),
                "max_to_p995_ratio": round(max_to_p995, 4) if max_to_p995 is not None else None,
            }

            if mod in ("t1c", "t2f"):
                content_hashes[mod] = _compression_independent_array_sha256(arr, target_dtype="<f4")
            if mod == "t1c" and compute_perceptual_sig and hinfo["ndim"] == 3 and n_nan == 0 and n_inf == 0:
                t1c_sig = _compute_lowres_perceptual_signature(arr, grid=8)

            # Accumulate union MRI nonzero mask (for outside-MRI-support annotation check)
            if hinfo["ndim"] == 3:
                if any_mri_nonzero is None:
                    any_mri_nonzero = nz_mask.copy()
                    all_mri_shape = tuple(arr.shape)
                elif tuple(arr.shape) == all_mri_shape:
                    any_mri_nonzero |= nz_mask
                else:
                    mri_shapes_consistent = False

            del arr, finite_mask, finite_vals, nz_mask
        except Exception as exc:
            issues.append(f"{mod}:unreadable:{type(exc).__name__}")
            modality_stats[mod] = {"present": True, "readable": False, "error": f"{type(exc).__name__}: {exc}"}

    # 2. Stream segmentation mask
    seg_stats: Dict[str, Any] = {"present": False, "readable": False}
    seg_path_str = case_entry["files"].get("seg")
    if seg_path_str:
        fp = Path(seg_path_str)
        if compute_raw_file_sha256:
            raw_file_hashes["seg"] = _sha256_file(fp)
        try:
            img = nib.load(str(fp))
            hinfo = _inspect_nifti_header(img)
            role_headers["seg"] = hinfo
            role_affines["seg"] = np.asarray(img.affine, dtype=np.float64)

            if hinfo["ndim"] != 3:
                issues.append(f"seg:non_3d_ndim_{hinfo['ndim']}")
            if not hinfo["affine_finite"] or abs(hinfo["affine_det"]) <= 1e-12:
                issues.append("seg:invalid_affine")
            if hinfo["qform_code"] == 0 and hinfo["sform_code"] == 0:
                issues.append("seg:both_qform_and_sform_zero")
            if hinfo["max_abs_sform_qform_diff"] is not None and hinfo["max_abs_sform_qform_diff"] > sform_qform_tol:
                issues.append(f"seg:sform_qform_mismatch_{hinfo['max_abs_sform_qform_diff']}")
            if hinfo["oblique_max_off_axis"] > 1e-3:
                issues.append(f"seg:oblique_affine_{hinfo['oblique_max_off_axis']}")

            raw_seg = np.asarray(img.dataobj, dtype=np.float64)
            n_nan = int(np.isnan(raw_seg).sum())
            n_inf = int(np.isinf(raw_seg).sum())
            if n_nan > 0:
                issues.append(f"seg:nan_voxels_{n_nan}")
            if n_inf > 0:
                issues.append(f"seg:inf_voxels_{n_inf}")

            finite_seg = raw_seg[np.isfinite(raw_seg)]
            max_frac_err = float(np.max(np.abs(finite_seg - np.rint(finite_seg)))) if finite_seg.size > 0 else 0.0
            integer_compatible = (n_nan == 0) and (n_inf == 0) and (max_frac_err <= 1e-6)
            if not integer_compatible:
                issues.append(f"seg:non_integer_values_max_frac_{max_frac_err:.6g}")

            seg_int = np.rint(np.nan_to_num(raw_seg, nan=0.0, posinf=0.0, neginf=0.0)).astype(np.int32)
            uniq_vals, uniq_counts = np.unique(seg_int, return_counts=True)
            label_counts_map = {int(u): int(c) for u, c in zip(uniq_vals.tolist(), uniq_counts.tolist())}
            unexpected_labels = [int(u) for u in uniq_vals.tolist() if int(u) not in EXPECTED_LABELS]
            if unexpected_labels:
                issues.append(f"seg:unexpected_labels_{','.join(map(str, unexpected_labels))}")

            content_hashes["seg"] = _compression_independent_array_sha256(seg_int, target_dtype="<i2")

            voxel_vol_cm3 = float(np.prod(hinfo["spacing_mm"])) / 1000.0 if len(hinfo["spacing_mm"]) == 3 else 0.001
            per_label: Dict[str, Any] = {}
            struct26 = np.ones((3, 3, 3), dtype=np.int8)
            for lbl in FOREGROUND_LABELS:
                code = LABEL_CODES[lbl]
                vox = int(label_counts_map.get(lbl, 0))
                comp_info = {
                    "n_components": 0,
                    "largest_component_voxels": 0,
                    "smallest_component_voxels": 0,
                    "n_tiny_components_lt10vox": 0,
                }
                if vox > 0 and hinfo["ndim"] == 3:
                    mask_l = seg_int == lbl
                    labeled, n_comp = ndimage.label(mask_l, structure=struct26)
                    if n_comp > 0:
                        comp_sizes = np.bincount(labeled.ravel())[1:]
                        comp_info = {
                            "n_components": int(n_comp),
                            "largest_component_voxels": int(comp_sizes.max()),
                            "smallest_component_voxels": int(comp_sizes.min()),
                            "n_tiny_components_lt10vox": int((comp_sizes < 10).sum()),
                        }
                    del mask_l, labeled
                per_label[code] = {
                    "label_id": lbl,
                    "present": vox > 0,
                    "voxels": vox,
                    "volume_cm3": round(vox * voxel_vol_cm3, 6),
                    "tiny_lt50": 0 < vox < 50,
                    "tiny_lt100": 0 < vox < 100,
                    "tiny_lt250": 0 < vox < 250,
                    **comp_info,
                }

            v_netc = per_label["NETC"]["voxels"]
            v_snfh = per_label["SNFH"]["voxels"]
            v_et = per_label["ET"]["voxels"]
            v_rc = per_label["RC"]["voxels"]
            composites = {
                "TC": {"voxels": v_netc + v_et, "volume_cm3": round((v_netc + v_et) * voxel_vol_cm3, 6)},
                "WT": {"voxels": v_netc + v_snfh + v_et, "volume_cm3": round((v_netc + v_snfh + v_et) * voxel_vol_cm3, 6)},
                "WL": {"voxels": v_netc + v_snfh + v_et + v_rc, "volume_cm3": round((v_netc + v_snfh + v_et + v_rc) * voxel_vol_cm3, 6)},
            }

            # Check label voxels outside nonzero-MRI support & outside MRI bounding box
            outside_support: Dict[str, Any] = {"evaluated": False}
            if any_mri_nonzero is not None and mri_shapes_consistent and tuple(seg_int.shape) == all_mri_shape:
                fg_seg = seg_int > 0
                out_nz = fg_seg & (~any_mri_nonzero)
                per_cls_out_nz = {LABEL_CODES[l]: int(((seg_int == l) & (~any_mri_nonzero)).sum()) for l in FOREGROUND_LABELS}

                if np.any(any_mri_nonzero):
                    coords = np.argwhere(any_mri_nonzero)
                    lo = coords.min(axis=0)
                    hi = coords.max(axis=0) + 1
                    bbox_shape = [int(hi[d] - lo[d]) for d in range(3)]
                    in_bbox = np.zeros(seg_int.shape, dtype=bool)
                    in_bbox[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]] = True
                    out_bbox = fg_seg & (~in_bbox)
                    per_cls_out_bbox = {LABEL_CODES[l]: int(((seg_int == l) & (~in_bbox)).sum()) for l in FOREGROUND_LABELS}
                    out_bbox_total = int(out_bbox.sum())
                    del in_bbox, out_bbox, coords
                else:
                    bbox_shape = [0, 0, 0]
                    out_bbox_total = int(fg_seg.sum())
                    per_cls_out_bbox = {LABEL_CODES[l]: int((seg_int == l).sum()) for l in FOREGROUND_LABELS}

                outside_support = {
                    "evaluated": True,
                    "mri_nonzero_bbox_shape": bbox_shape,
                    "label_voxels_outside_mri_nonzero_total": int(out_nz.sum()),
                    "label_voxels_outside_mri_nonzero_per_class": per_cls_out_nz,
                    "label_voxels_outside_mri_bbox_total": out_bbox_total,
                    "label_voxels_outside_mri_bbox_per_class": per_cls_out_bbox,
                }
                if out_bbox_total > 0:
                    issues.append(f"seg:label_voxels_outside_mri_bbox_{out_bbox_total}")
                del fg_seg, out_nz

            seg_stats = {
                "present": True,
                "readable": True,
                "n_nan": n_nan,
                "n_inf": n_inf,
                "integer_compatible": integer_compatible,
                "max_abs_fractional_error": round(max_frac_err, 8),
                "unique_labels": [int(u) for u in uniq_vals.tolist()],
                "unexpected_labels": unexpected_labels,
                "label_counts": {str(k): v for k, v in label_counts_map.items()},
                "per_label": per_label,
                "composites": composites,
                "outside_mri_support": outside_support,
            }
            del raw_seg, finite_seg, seg_int
        except Exception as exc:
            issues.append(f"seg:unreadable:{type(exc).__name__}")
            seg_stats = {"present": True, "readable": False, "error": f"{type(exc).__name__}: {exc}"}

    # 3. Within-case cross-modality and modality-to-mask alignment checks
    alignment: Dict[str, Any] = {
        "reference_role": None,
        "all_shapes_match": False,
        "all_spacings_match": False,
        "all_orientations_match": False,
        "all_affines_match": False,
        "max_abs_affine_diff": None,
        "mismatched_roles": [],
    }
    ref_role = "t1c" if "t1c" in role_headers else (next(iter(role_headers), None))
    if ref_role is not None:
        ref_h = role_headers[ref_role]
        ref_aff = role_affines[ref_role]
        shapes_ok = True
        spacings_ok = True
        ornts_ok = True
        affs_ok = True
        max_aff_diff = 0.0
        bad_roles: List[str] = []
        for r, h in role_headers.items():
            if r == ref_role:
                continue
            r_bad = False
            if h["shape"] != ref_h["shape"]:
                shapes_ok = False
                r_bad = True
            if len(h["spacing_mm"]) != len(ref_h["spacing_mm"]) or not np.allclose(h["spacing_mm"], ref_h["spacing_mm"], atol=spacing_tol_mm):
                spacings_ok = False
                r_bad = True
            if h["axcodes"] != ref_h["axcodes"]:
                ornts_ok = False
                r_bad = True
            diff = float(np.max(np.abs(role_affines[r] - ref_aff)))
            max_aff_diff = max(max_aff_diff, diff)
            if diff > affine_tol:
                affs_ok = False
                r_bad = True
            if r_bad:
                bad_roles.append(r)

        alignment = {
            "reference_role": ref_role,
            "all_shapes_match": shapes_ok,
            "all_spacings_match": spacings_ok,
            "all_orientations_match": ornts_ok,
            "all_affines_match": affs_ok,
            "max_abs_affine_diff": round(max_aff_diff, 6),
            "mismatched_roles": bad_roles,
        }
        if not shapes_ok:
            issues.append(f"alignment:shape_mismatch:{','.join(bad_roles)}")
        if not spacings_ok:
            issues.append(f"alignment:spacing_mismatch:{','.join(bad_roles)}")
        if not ornts_ok:
            issues.append(f"alignment:orientation_mismatch:{','.join(bad_roles)}")
        if not affs_ok:
            issues.append(f"alignment:affine_mismatch_max_{max_aff_diff:.5g}")

    # Determine core technical usability (strictly reporting status without modifying data)
    all_5_readable = all(
        modality_stats.get(m, {}).get("readable", False) for m in MRI_MODALITIES
    ) and bool(seg_stats.get("readable", False))
    all_mri_finite_nonempty = all(
        modality_stats.get(m, {}).get("n_nan", 1) == 0
        and modality_stats.get(m, {}).get("n_inf", 1) == 0
        and not modality_stats.get(m, {}).get("is_empty", True)
        and not modality_stats.get(m, {}).get("is_constant", True)
        for m in MRI_MODALITIES
    )
    labels_valid = (
        bool(seg_stats.get("integer_compatible", False))
        and len(seg_stats.get("unexpected_labels", ["x"])) == 0
    )
    geometry_aligned = (
        alignment["all_shapes_match"]
        and alignment["all_spacings_match"]
        and alignment["all_orientations_match"]
        and alignment["all_affines_match"]
        and all(role_headers.get(r, {}).get("ndim") == 3 for r in REQUIRED_ROLES)
    )
    is_usable_case = bool(
        case_entry["is_complete_5file"]
        and all_5_readable
        and all_mri_finite_nonempty
        and labels_valid
        and geometry_aligned
    )

    # Primary geometry summary from ref_role
    ref_geom = role_headers.get(ref_role, {}) if ref_role else {}

    del any_mri_nonzero
    return {
        "case_key": case_key,
        "patient_id": case_entry["patient_id"],
        "timepoint_id": case_entry["timepoint_id"],
        "is_complete_5file": bool(case_entry["is_complete_5file"]),
        "is_usable_case": is_usable_case,
        "files": dict(case_entry["files"]),
        "primary_geometry": {
            "shape": ref_geom.get("shape"),
            "spacing_mm": ref_geom.get("spacing_mm"),
            "axcodes": ref_geom.get("axcodes"),
            "oblique_max_off_axis": ref_geom.get("oblique_max_off_axis"),
        },
        "role_headers": role_headers,
        "alignment": alignment,
        "modality_stats": modality_stats,
        "seg_stats": seg_stats,
        "content_hashes": content_hashes,
        "raw_file_hashes": raw_file_hashes,
        "t1c_perceptual_sig": t1c_sig,
        "issues": issues,
    }


def _case_cache_filename(case_key: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.\-]", "__", case_key) + ".json"


def _case_input_fingerprint(
    case_entry: Mapping[str, Any],
    *,
    dataset_version_hint: str,
    compute_raw_file_sha256: bool,
    compute_perceptual_sig: bool,
) -> str:
    payload = {
        "schema": MU_GLIOMA_AUDIT_SCHEMA_VERSION,
        "dataset_version_hint": dataset_version_hint,
        "compute_raw_file_sha256": compute_raw_file_sha256,
        "compute_perceptual_sig": compute_perceptual_sig,
        "case_key": case_entry["case_key"],
        "is_complete_5file": case_entry["is_complete_5file"],
        "file_stats": case_entry["file_stats"],
    }
    return _sha256_text(json.dumps(payload, sort_keys=True))


def run_mu_glioma_post_case_audit(
    inventory: Mapping[str, Any],
    *,
    cache_dir: Path,
    dataset_version_hint: str = "unspecified",
    compute_raw_file_sha256: bool = True,
    compute_perceptual_sig: bool = True,
    progress_every: int = 25,
    max_cases: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Execute CPU-only per-case NIfTI integrity, label, and fingerprint auditing with
    resumable per-case JSON caching and explicit bounded-memory GC.
    """
    cache_cases_dir = Path(cache_dir) / "cases"
    cache_cases_dir.mkdir(parents=True, exist_ok=True)

    all_inventory_cases = list(inventory["cases"])
    n_total_inventory = len(all_inventory_cases)
    cases_in = all_inventory_cases[: int(max_cases)] if max_cases is not None else all_inventory_cases
    n_total = len(cases_in)
    n_unaudited = n_total_inventory - n_total
    is_partial_audit = n_unaudited > 0
    if is_partial_audit:
        print(
            f"[PARTIAL DEBUG AUDIT] max_cases={max_cases}: auditing only {n_total}/{n_total_inventory} "
            f"timepoints ({n_unaudited} unaudited). Results do NOT represent full-cohort verification.",
            flush=True,
        )
    results: List[Dict[str, Any]] = []
    n_cache_hits = 0
    n_computed = 0
    t0 = time.perf_counter()

    for idx, c_entry in enumerate(cases_in, start=1):
        fp_key = _case_input_fingerprint(
            c_entry,
            dataset_version_hint=dataset_version_hint,
            compute_raw_file_sha256=compute_raw_file_sha256,
            compute_perceptual_sig=compute_perceptual_sig,
        )
        cpath = cache_cases_dir / _case_cache_filename(c_entry["case_key"])
        loaded_rec: Optional[Dict[str, Any]] = None

        if cpath.is_file():
            try:
                blob = json.loads(cpath.read_text(encoding="utf-8"))
                if blob.get("cache_fingerprint") == fp_key and isinstance(blob.get("record"), dict):
                    loaded_rec = blob["record"]
                    n_cache_hits += 1
            except Exception:
                loaded_rec = None

        if loaded_rec is None:
            loaded_rec = audit_single_mu_case(
                c_entry,
                compute_raw_file_sha256=compute_raw_file_sha256,
                compute_perceptual_sig=compute_perceptual_sig,
            )
            tmp_p = cpath.with_suffix(".tmp")
            tmp_p.write_text(
                json.dumps({"cache_fingerprint": fp_key, "record": loaded_rec}, indent=None),
                encoding="utf-8",
            )
            tmp_p.replace(cpath)
            n_computed += 1
            if n_computed % 10 == 0:
                gc.collect()

        results.append(loaded_rec)
        if progress_every > 0 and (idx % progress_every == 0 or idx == n_total):
            elapsed = time.perf_counter() - t0
            rate = idx / max(elapsed, 1e-6)
            eta = (n_total - idx) / max(rate, 1e-6)
            print(
                f"[MU-Glioma-Post Audit] {idx}/{n_total} cases "
                f"(cached={n_cache_hits}, computed={n_computed}, elapsed={elapsed:.1f}s, eta={eta:.1f}s)",
                flush=True,
            )

    return {
        "n_total_inventory_cases": n_total_inventory,
        "n_audited": len(results),
        "n_unaudited_due_to_max_cases": n_unaudited,
        "max_cases_limit": int(max_cases) if max_cases is not None else None,
        "is_partial_audit": is_partial_audit,
        "n_cache_hits": n_cache_hits,
        "n_computed": n_computed,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "case_records": results,
    }


def analyze_duplicates_and_near_duplicates(
    case_records: Sequence[Mapping[str, Any]],
    *,
    near_dup_cosine_threshold: float = 0.995,
    max_near_dup_pairs: int = 200,
) -> Dict[str, Any]:
    """
    Identify compression-independent exact content duplicates (t1c, t2f, seg)
    and flag near-duplicate T1c candidates (cosine >= threshold).
    Near-duplicate similarity is explicitly flagged for manual review — NOT
    treated as proof of duplication.
    """
    exact_groups: Dict[str, List[Dict[str, Any]]] = {}
    for role in ("t1c", "t2f", "seg"):
        by_hash: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        for rec in case_records:
            h = rec.get("content_hashes", {}).get(role)
            if h:
                by_hash[h].append((rec["case_key"], rec["patient_id"]))
        dups = []
        for h, items in sorted(by_hash.items()):
            if len(items) > 1:
                pids = sorted({p for _, p in items})
                dups.append(
                    {
                        "content_sha256": h,
                        "n_cases": len(items),
                        "cross_patient": len(pids) > 1,
                        "patients": pids,
                        "cases": [c for c, _ in items],
                    }
                )
        exact_groups[role] = dups

    # Near-duplicate candidate flagging via vectorized cosine similarity on 512-dim unit vectors
    sig_cases: List[Tuple[str, str, List[float]]] = []
    for rec in case_records:
        sig = rec.get("t1c_perceptual_sig")
        if sig is not None:
            sig_cases.append((rec["case_key"], rec["patient_id"], sig))

    near_pairs_cross: List[Dict[str, Any]] = []
    near_pairs_within: List[Dict[str, Any]] = []
    if len(sig_cases) >= 2:
        mat = np.asarray([s[2] for s in sig_cases], dtype=np.float32)
        sim = mat @ mat.T
        n = len(sig_cases)
        # Check upper triangle excluding exact t1c hash matches
        t1c_hashes = {r["case_key"]: r.get("content_hashes", {}).get("t1c") for r in case_records}
        rows_i, cols_j = np.where(np.triu(sim >= near_dup_cosine_threshold, k=1))
        for i, j in zip(rows_i.tolist(), cols_j.tolist()):
            ci, pi, _ = sig_cases[i]
            cj, pj, _ = sig_cases[j]
            if t1c_hashes.get(ci) and t1c_hashes.get(ci) == t1c_hashes.get(cj):
                continue  # Already captured as exact content duplicate
            pair = {
                "case_a": ci,
                "case_b": cj,
                "patient_a": pi,
                "patient_b": pj,
                "cross_patient": pi != pj,
                "t1c_lowres_cosine": round(float(sim[i, j]), 6),
                "interpretation": "near_duplicate_flag_requires_manual_review_not_proof",
            }
            if pi != pj:
                near_pairs_cross.append(pair)
            else:
                near_pairs_within.append(pair)
        near_pairs_cross.sort(key=lambda x: (-x["t1c_lowres_cosine"], x["case_a"], x["case_b"]))
        near_pairs_within.sort(key=lambda x: (-x["t1c_lowres_cosine"], x["case_a"], x["case_b"]))

    return {
        "exact_content_duplicates": exact_groups,
        "n_exact_t1c_dup_groups": len(exact_groups["t1c"]),
        "n_exact_t1c_cross_patient_groups": sum(1 for g in exact_groups["t1c"] if g["cross_patient"]),
        "n_exact_seg_dup_groups": len(exact_groups["seg"]),
        "near_duplicate_cosine_threshold": near_dup_cosine_threshold,
        "n_near_dup_cross_patient_flags": len(near_pairs_cross),
        "n_near_dup_within_patient_flags": len(near_pairs_within),
        "near_dup_cross_patient_flags": near_pairs_cross[:max_near_dup_pairs],
        "near_dup_within_patient_flags": near_pairs_within[:max_near_dup_pairs],
        "near_duplicate_disclaimer": (
            "Near-duplicate cosine similarity is a screening flag requiring visual/clinical review, "
            "NOT proof of duplication (especially across consecutive longitudinal scans of the same patient)."
        ),
    }


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 5: COMPATIBILITY WITH CRANIOVISION V2 CONTRACT & BRATS OVERLAP
# ══════════════════════════════════════════════════════════════════════════════


def aggregate_cohort_statistics(case_records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Aggregate Stage 3 & Stage 4 metrics across all audited cases."""
    n_total = len(case_records)
    usable = [r for r in case_records if r["is_usable_case"]]
    shape_counts: Counter[str] = Counter()
    spacing_counts: Counter[str] = Counter()
    axcodes_counts: Counter[str] = Counter()
    issue_counts: Counter[str] = Counter()
    unexpected_label_cases: List[str] = []
    non_integer_mask_cases: List[str] = []
    sform_qform_mismatch_cases: List[str] = []
    oblique_cases: List[str] = []
    outside_bbox_cases: List[Dict[str, Any]] = []
    outside_nz_cases: List[Dict[str, Any]] = []
    bbox_shapes: List[List[int]] = []

    per_label_vols: Dict[str, List[float]] = {LABEL_CODES[l]: [] for l in FOREGROUND_LABELS}
    per_label_present: Counter[str] = Counter()
    per_label_tiny50: Counter[str] = Counter()
    per_label_tiny100: Counter[str] = Counter()
    per_label_tiny250: Counter[str] = Counter()
    per_label_components: Dict[str, List[int]] = {LABEL_CODES[l]: [] for l in FOREGROUND_LABELS}
    outside_nz_per_class_total: Counter[str] = Counter()
    outside_bbox_per_class_total: Counter[str] = Counter()

    neg_intensity_cases: Counter[str] = Counter()
    tail_outlier_cases: Counter[str] = Counter()
    high_nz_frac_cases: Counter[str] = Counter()

    for r in case_records:
        pg = r["primary_geometry"]
        if pg.get("shape"):
            shape_counts["x".join(map(str, pg["shape"]))] += 1
        if pg.get("spacing_mm"):
            spacing_counts["x".join(f"{x:.3f}" for x in pg["spacing_mm"])] += 1
        if pg.get("axcodes"):
            axcodes_counts[str(pg["axcodes"])] += 1

        for iss in r["issues"]:
            prefix = iss.split(":")[0] + ":" + (iss.split(":")[1] if len(iss.split(":")) > 1 else "")
            issue_counts[prefix] += 1
            if "sform_qform_mismatch" in iss:
                sform_qform_mismatch_cases.append(r["case_key"])
            if "oblique_affine" in iss:
                oblique_cases.append(r["case_key"])

        for mod in MRI_MODALITIES:
            ms = r["modality_stats"].get(mod, {})
            if ms.get("n_negative_voxels", 0) > 0:
                neg_intensity_cases[mod] += 1
            if (ms.get("max_to_p995_ratio") or 0.0) > 10.0:
                tail_outlier_cases[mod] += 1
            if (ms.get("nonzero_fraction") or 0.0) > 0.55:
                high_nz_frac_cases[mod] += 1

        ss = r["seg_stats"]
        if ss.get("readable"):
            if not ss.get("integer_compatible", False):
                non_integer_mask_cases.append(r["case_key"])
            if ss.get("unexpected_labels"):
                unexpected_label_cases.append(r["case_key"])

            for code, lrec in ss.get("per_label", {}).items():
                if lrec["present"]:
                    per_label_present[code] += 1
                    per_label_vols[code].append(float(lrec["volume_cm3"]))
                    per_label_components[code].append(int(lrec["n_components"]))
                if lrec["tiny_lt50"]:
                    per_label_tiny50[code] += 1
                if lrec["tiny_lt100"]:
                    per_label_tiny100[code] += 1
                if lrec["tiny_lt250"]:
                    per_label_tiny250[code] += 1

            osup = ss.get("outside_mri_support", {})
            if osup.get("evaluated"):
                if osup.get("mri_nonzero_bbox_shape"):
                    bbox_shapes.append(osup["mri_nonzero_bbox_shape"])
                if osup["label_voxels_outside_mri_nonzero_total"] > 0:
                    outside_nz_cases.append(
                        {
                            "case_key": r["case_key"],
                            "total_voxels": osup["label_voxels_outside_mri_nonzero_total"],
                            "per_class": osup["label_voxels_outside_mri_nonzero_per_class"],
                        }
                    )
                    for c, v in osup["label_voxels_outside_mri_nonzero_per_class"].items():
                        outside_nz_per_class_total[c] += int(v)
                if osup["label_voxels_outside_mri_bbox_total"] > 0:
                    outside_bbox_cases.append(
                        {
                            "case_key": r["case_key"],
                            "total_voxels": osup["label_voxels_outside_mri_bbox_total"],
                            "per_class": osup["label_voxels_outside_mri_bbox_per_class"],
                        }
                    )
                    for c, v in osup["label_voxels_outside_mri_bbox_per_class"].items():
                        outside_bbox_per_class_total[c] += int(v)

    def _quantiles(vals: List[float]) -> Dict[str, Optional[float]]:
        if not vals:
            return {"min": None, "p25": None, "median": None, "p75": None, "max": None, "mean": None}
        a = np.asarray(vals, dtype=np.float64)
        return {
            "min": round(float(a.min()), 4),
            "p25": round(float(np.percentile(a, 25)), 4),
            "median": round(float(np.median(a)), 4),
            "p75": round(float(np.percentile(a, 75)), 4),
            "max": round(float(a.max()), 4),
            "mean": round(float(a.mean()), 4),
        }

    n_readable_seg = sum(1 for r in case_records if r["seg_stats"].get("readable"))
    label_summary = {}
    for lbl in FOREGROUND_LABELS:
        code = LABEL_CODES[lbl]
        label_summary[code] = {
            "label_id": lbl,
            "present_scans": int(per_label_present[code]),
            "prevalence_pct": round(100.0 * per_label_present[code] / max(1, n_readable_seg), 2),
            "tiny_lt50_scans": int(per_label_tiny50[code]),
            "tiny_lt100_scans": int(per_label_tiny100[code]),
            "tiny_lt250_scans": int(per_label_tiny250[code]),
            "volume_cm3_present": _quantiles(per_label_vols[code]),
            "components_present": _quantiles([float(x) for x in per_label_components[code]]),
        }

    bbox_summary = None
    if bbox_shapes:
        ba = np.asarray(bbox_shapes, dtype=np.int64)
        bbox_summary = {
            "min_xyz": ba.min(axis=0).tolist(),
            "median_xyz": [int(round(x)) for x in np.median(ba, axis=0).tolist()],
            "max_xyz": ba.max(axis=0).tolist(),
        }

    return {
        "n_audited_cases": n_total,
        "n_usable_cases": len(usable),
        "n_non_usable_cases": n_total - len(usable),
        "geometry_distributions": {
            "shapes": dict(shape_counts.most_common()),
            "spacings_mm": dict(spacing_counts.most_common()),
            "orientations_axcodes": dict(axcodes_counts.most_common()),
            "n_sform_qform_mismatch_cases": len(set(sform_qform_mismatch_cases)),
            "n_oblique_affine_cases": len(set(oblique_cases)),
        },
        "intensity_flags": {
            "negative_voxels_by_modality": {m: int(neg_intensity_cases[m]) for m in MRI_MODALITIES},
            "tail_ratio_gt10_by_modality": {m: int(tail_outlier_cases[m]) for m in MRI_MODALITIES},
            "nonzero_frac_gt055_by_modality": {m: int(high_nz_frac_cases[m]) for m in MRI_MODALITIES},
        },
        "label_integrity": {
            "n_readable_seg": n_readable_seg,
            "n_non_integer_mask_cases": len(non_integer_mask_cases),
            "n_unexpected_label_cases": len(unexpected_label_cases),
            "non_integer_mask_cases": non_integer_mask_cases[:50],
            "unexpected_label_cases": unexpected_label_cases[:50],
            "per_label_summary": label_summary,
        },
        "outside_mri_support": {
            "n_cases_label_outside_mri_nonzero": len(outside_nz_cases),
            "total_voxels_outside_mri_nonzero_per_class": {LABEL_CODES[l]: int(outside_nz_per_class_total[LABEL_CODES[l]]) for l in FOREGROUND_LABELS},
            "n_cases_label_outside_mri_bbox": len(outside_bbox_cases),
            "total_voxels_outside_mri_bbox_per_class": {LABEL_CODES[l]: int(outside_bbox_per_class_total[LABEL_CODES[l]]) for l in FOREGROUND_LABELS},
            "worst_outside_bbox_cases": sorted(outside_bbox_cases, key=lambda x: (-x["total_voxels"], x["case_key"]))[:20],
            "worst_outside_nonzero_cases": sorted(outside_nz_cases, key=lambda x: (-x["total_voxels"], x["case_key"]))[:20],
            "mri_nonzero_bbox_extent_summary": bbox_summary,
        },
        "issue_prefix_counts": dict(issue_counts.most_common()),
    }


def assess_v2_compatibility_and_overlap(
    case_records: Sequence[Mapping[str, Any]],
    agg: Mapping[str, Any],
    *,
    brats_manifest_path: Optional[Path] = None,
    brats_content_hashes_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Stage 5: Compare MU-Glioma-Post against CranioVision's fixed v2 preprocessing
    and 5-label contract without assuming automatic suitability, and assess
    possible overlap with the existing BraTS-GLI 2024 cohort.
    """
    v2_ref = CRANIOVISION_V2_REFERENCE_CONTRACT
    target_spacing = tuple(v2_ref["target_spacing_mm"])
    spacing_tol = float(v2_ref["spacing_tolerance_mm"])
    target_ornt = str(v2_ref["target_orientation"])

    # 1. Five-label contract
    n_unexp = agg["label_integrity"]["n_unexpected_label_cases"]
    n_nonint = agg["label_integrity"]["n_non_integer_mask_cases"]
    label_compat = "compatible_5class_0_to_4" if (n_unexp == 0 and n_nonint == 0) else "incompatible_labels_detected"

    # 2. Geometry / spacing / resampling impact on native-space restoration
    non_unit_spacing_cases = []
    non_ras_cases = []
    shapes_seen = list(agg["geometry_distributions"]["shapes"].keys())
    for r in case_records:
        sp = r["primary_geometry"].get("spacing_mm")
        ax = r["primary_geometry"].get("axcodes")
        if sp and len(sp) == 3 and not np.allclose(sp, target_spacing, atol=spacing_tol):
            non_unit_spacing_cases.append(r["case_key"])
        if ax and ax != target_ornt:
            non_ras_cases.append(r["case_key"])

    # Note BraTS-GLI 2024 native shape is 182x218x182 (MNI-152, LAS); SRI24 is 240x240x155
    atlas_differs_from_brats2024 = any(s != "182x218x182" for s in shapes_seen)
    resampling_triggered = len(non_unit_spacing_cases) > 0
    geom_status = (
        "conditional_review_required"
        if (atlas_differs_from_brats2024 or resampling_triggered or agg["geometry_distributions"]["n_oblique_affine_cases"] > 0 or agg["geometry_distributions"]["n_sform_qform_mismatch_cases"] > 0)
        else "compatible_no_resampling"
    )

    # 3. Image-based foreground cropping risk
    n_out_bbox = agg["outside_mri_support"]["n_cases_label_outside_mri_bbox"]
    n_out_nz = agg["outside_mri_support"]["n_cases_label_outside_mri_nonzero"]
    crop_status = (
        "incompatible_silent_annotation_loss_risk"
        if n_out_bbox > 0
        else ("conditional_review_required" if n_out_nz > 0 else "compatible_zero_bbox_loss")
    )

    # 4. Normalization suitability
    any_neg = sum(agg["intensity_flags"]["negative_voxels_by_modality"].values())
    any_high_nz = sum(agg["intensity_flags"]["nonzero_frac_gt055_by_modality"].values())
    any_tail = sum(agg["intensity_flags"]["tail_ratio_gt10_by_modality"].values())
    norm_status = (
        "conditional_review_required"
        if (any_neg > 0 or any_high_nz > 0 or any_tail > 0)
        else "compatible_zscore_over_nonzero"
    )

    # 5. Padding & native-space restoration
    restoration_notes = []
    if resampling_triggered:
        restoration_notes.append(
            f"{len(non_unit_spacing_cases)} cases have spacing outside 1.0 +/- {spacing_tol} mm; "
            "v2 preprocessing would resample them, meaning voxel-exact native restoration is NOT guaranteed."
        )
    else:
        restoration_notes.append(
            "All audited cases match 1.0 mm isotropic spacing within tolerance; v2 reorientation (axis flips/permutations), "
            "cropping, and symmetric divisible-by-32 padding are invertible without interpolation (provided no label lies outside the MRI bbox)."
        )

    # 6. BraTS-GLI 2024 cohort overlap assessment
    brats_patients: List[str] = []
    brats_outer_test_patients_f0: List[str] = []
    if brats_manifest_path is not None and Path(brats_manifest_path).is_file():
        bm = json.loads(Path(brats_manifest_path).read_text(encoding="utf-8"))
        f0 = bm["folds"][0]
        brats_patients = sorted(set(f0["train_patients"]) | set(f0["val_patients"]) | set(f0["test_patients"]))
        brats_outer_test_patients_f0 = sorted(f0["test_patients"])

    mu_patients = sorted({r["patient_id"] for r in case_records})
    exact_id_overlap = sorted(set(mu_patients) & set(brats_patients))

    exact_hash_matches: List[Dict[str, Any]] = []
    brats_hashes_checked = False
    if brats_content_hashes_path is not None and Path(brats_content_hashes_path).is_file():
        bh = json.loads(Path(brats_content_hashes_path).read_text(encoding="utf-8"))
        brats_t1c_map = bh.get("t1c_content_sha256", {})
        brats_seg_map = bh.get("seg_content_sha256", {})
        brats_hashes_checked = True
        for r in case_records:
            ht = r.get("content_hashes", {}).get("t1c")
            hs = r.get("content_hashes", {}).get("seg")
            if ht and ht in brats_t1c_map:
                exact_hash_matches.append({"mu_case": r["case_key"], "brats_case": brats_t1c_map[ht], "role": "t1c"})
            if hs and hs in brats_seg_map:
                exact_hash_matches.append({"mu_case": r["case_key"], "brats_case": brats_seg_map[hs], "role": "seg"})

    if exact_id_overlap or exact_hash_matches:
        overlap_status = "exact_overlap_detected"
    else:
        overlap_status = "unresolved_possible_overlap"

    return {
        "cranovision_v2_reference_contract": dict(v2_ref),
        "compatibility_checks": {
            "five_label_schema": {
                "status": label_compat,
                "documented_match": n_unexp == 0 and n_nonint == 0,
                "n_unexpected_label_cases": n_unexp,
                "n_non_integer_mask_cases": n_nonint,
            },
            "atlas_and_geometry": {
                "status": geom_status,
                "observed_shapes": agg["geometry_distributions"]["shapes"],
                "observed_orientations": agg["geometry_distributions"]["orientations_axcodes"],
                "observed_spacings_mm": agg["geometry_distributions"]["spacings_mm"],
                "atlas_shape_differs_from_brats2024_182x218x182": atlas_differs_from_brats2024,
                "n_non_unit_spacing_cases": len(non_unit_spacing_cases),
                "n_reorientation_required_cases": len(non_ras_cases),
                "note": (
                    "Different atlas/FOV geometry (e.g., SRI24 240x240x155 vs. BraTS-GLI 2024 MNI 182x218x182) "
                    "represents a domain/registration shift; do NOT assume zero-shot compatibility without empirical verification."
                ),
            },
            "normalization": {
                "status": norm_status,
                "negative_voxel_counts_by_mod": agg["intensity_flags"]["negative_voxels_by_modality"],
                "tail_ratio_gt10_by_mod": agg["intensity_flags"]["tail_ratio_gt10_by_modality"],
                "high_nonzero_frac_gt055_by_mod": agg["intensity_flags"]["nonzero_frac_gt055_by_modality"],
                "note": (
                    "v2 z-score normalization assumes skull-stripped background == 0 and well-behaved positive intensities. "
                    "Negative values, un-skull-stripped backgrounds, or extreme intensity spikes require explicit review."
                ),
            },
            "foreground_cropping_and_padding": {
                "status": crop_status,
                "n_cases_label_outside_mri_bbox": n_out_bbox,
                "n_cases_label_outside_mri_nonzero": n_out_nz,
                "mri_nonzero_bbox_extent_summary": agg["outside_mri_support"]["mri_nonzero_bbox_extent_summary"],
                "note": (
                    "Any case with label voxels outside the MRI nonzero bounding box would lose annotations under "
                    "v2 image-only foreground cropping."
                ),
            },
            "native_space_restoration": {
                "status": "conditional_review_required" if (resampling_triggered or n_out_bbox > 0) else "compatible_exact_restoration",
                "notes": restoration_notes,
            },
        },
        "brats_cohort_overlap": {
            "status": overlap_status,
            "brats_manifest_checked": bool(brats_patients),
            "n_brats_patients_checked": len(brats_patients),
            "n_brats_fold0_outer_test_patients_locked": len(brats_outer_test_patients_f0),
            "n_mu_patients": len(mu_patients),
            "exact_patient_id_matches": exact_id_overlap,
            "brats_content_hashes_checked": brats_hashes_checked,
            "exact_content_hash_matches": exact_hash_matches,
            "independence_disclaimer": (
                "Different patient identifiers (PatientID_* vs BraTS-GLI-*) and different preprocessing/atlas "
                "registration (e.g., SRI24 vs MNI) do NOT establish cohort independence. Without an authoritative "
                "cross-collection subject linkage check, possible overlap remains UNRESOLVED."
            ),
            "mandatory_holdout_guardrail": (
                "Preserve ALL existing BraTS held-out outer-test patients strictly isolated from any training "
                "involving MU-Glioma-Post; treat MU-Glioma-Post as a separate cohort/external evaluation dataset "
                "until institutional overlap is definitively ruled out."
            ),
        },
    }


# ══════════════════════════════════════════════════════════════════════════════
# FINAL REPORT (STRICTLY SEPARATED STATUSES — NEVER COLLAPSED TO SINGLE PASS)
# ══════════════════════════════════════════════════════════════════════════════


def build_mu_glioma_final_report(
    *,
    provenance: Mapping[str, Any],
    inventory: Mapping[str, Any],
    audit_run: Mapping[str, Any],
    agg: Mapping[str, Any],
    duplicates: Mapping[str, Any],
    compatibility: Mapping[str, Any],
) -> Dict[str, Any]:
    """
    Build the final structured report keeping file integrity, completeness,
    label compatibility, provenance verification, and BraTS overlap strictly
    separate (never collapsing unresolved provenance or overlap into PASS).
    """
    case_records = audit_run["case_records"]
    usable_cases = [r["case_key"] for r in case_records if r["is_usable_case"]]
    usable_patients = sorted({r["patient_id"] for r in case_records if r["is_usable_case"]})
    non_usable_cases = [
        {"case_key": r["case_key"], "issues": r["issues"]}
        for r in case_records
        if not r["is_usable_case"]
    ]

    # 1. File & geometry integrity status (strictly technical)
    n_unreadable = sum(
        1
        for r in case_records
        if any(not r["modality_stats"].get(m, {}).get("readable", False) for m in MRI_MODALITIES if r["files"].get(m))
        or (r["files"].get("seg") and not r["seg_stats"].get("readable", False))
    )
    n_align_err = sum(
        1
        for r in case_records
        if r["is_complete_5file"]
        and not (
            r["alignment"]["all_shapes_match"]
            and r["alignment"]["all_spacings_match"]
            and r["alignment"]["all_orientations_match"]
            and r["alignment"]["all_affines_match"]
        )
    )
    n_nonfinite_or_empty = sum(
        1
        for r in case_records
        if any(
            r["modality_stats"].get(m, {}).get("readable")
            and (
                r["modality_stats"][m].get("n_nan", 0) > 0
                or r["modality_stats"][m].get("n_inf", 0) > 0
                or r["modality_stats"][m].get("is_empty", False)
                or r["modality_stats"][m].get("is_constant", False)
            )
            for m in MRI_MODALITIES
        )
    )
    n_total_inv = int(audit_run.get("n_total_inventory_cases", inventory["counts"]["n_timepoint_folders"]))
    n_audited = len(case_records)
    n_unaudited = max(0, n_total_inv - n_audited)
    is_partial_audit = bool(audit_run.get("is_partial_audit", False)) or (n_unaudited > 0)
    max_cases_limit = audit_run.get("max_cases_limit")

    file_integrity_base = (
        "verified_clean"
        if (n_unreadable == 0 and n_align_err == 0 and n_nonfinite_or_empty == 0 and agg["geometry_distributions"]["n_sform_qform_mismatch_cases"] == 0)
        else "issues_found"
    )
    file_integrity_status = f"partial_audit_only__{file_integrity_base}_on_subset" if is_partial_audit else file_integrity_base

    # 2. Completeness status
    completeness_base = (
        "complete_all_timepoints_have_5_files"
        if inventory["counts"]["n_incomplete_cases"] == 0
        else "partial_incomplete_timepoints_present"
    )
    completeness_status = f"partial_audit_only__{completeness_base}" if is_partial_audit else completeness_base

    # 3. Label compatibility status
    label_compat_base = compatibility["compatibility_checks"]["five_label_schema"]["status"]
    label_compat_status = f"partial_audit_only__{label_compat_base}_on_subset" if is_partial_audit else label_compat_base

    # 4. Provenance verification status (NEVER collapsed into PASS!)
    provenance_status = provenance["provenance_status"]

    # 5. BraTS overlap status (NEVER collapsed into PASS!)
    overlap_status = compatibility["brats_cohort_overlap"]["status"]

    unresolved_issues: List[str] = []
    if is_partial_audit:
        unresolved_issues.append(
            f"PARTIAL DEBUG AUDIT (MAX_CASES_DEBUG={max_cases_limit}): only {n_audited}/{n_total_inv} "
            f"timepoints were audited ({n_unaudited} unaudited). Full-cohort verification has NOT been performed."
        )
    oc = provenance.get("official_comparison", {})
    if provenance_status == "official_equivalence_unverified":
        unresolved_issues.append(
            "Provenance: official equivalence unverified (no reference manifest supplied for checksum comparison)."
        )
    elif provenance_status == "partial_manifest_match":
        unresolved_issues.append(
            f"Provenance: partial manifest match only — {oc.get('matched_files', 0)}/{oc.get('total_dataset_files', 0)} "
            f"files matched ({oc.get('uncovered_count', 0)} uncovered files remain unverified; NOT full-dataset official equivalence)."
        )
    elif provenance_status == "manifest_mismatch_detected":
        unresolved_issues.append(
            f"Provenance: supplied-reference manifest mismatch detected (mismatched={oc.get('mismatched_count', 0)}, "
            f"missing={oc.get('missing_count', 0)}, uncovered={oc.get('uncovered_count', 0)})."
        )
    elif provenance_status == "complete_supplied_manifest_match":
        unresolved_issues.append(
            "Provenance caveat: 100% match against user-supplied reference manifest only "
            f"(source={oc.get('manifest_source')}, release={oc.get('manifest_release_identity')}); "
            "independent official TCIA authority depends on external manifest provenance."
        )
    if overlap_status != "verified_disjoint_via_official_linkage":
        unresolved_issues.append(
            f"BraTS cohort overlap: {overlap_status} — different IDs/preprocessing do not prove independence."
        )
    if not inventory["clinical_spreadsheets"]["present"]:
        unresolved_issues.append(
            "Clinical spreadsheets not attached: demographics, molecular markers, treatment history, and progression labels cannot be assessed."
        )
    if inventory["counts"]["n_incomplete_cases"] > 0:
        unresolved_issues.append(
            f"{inventory['counts']['n_incomplete_cases']} timepoints are incomplete (missing required modalities/mask or duplicate roles)."
        )
    if agg["outside_mri_support"]["n_cases_label_outside_mri_bbox"] > 0:
        unresolved_issues.append(
            f"{agg['outside_mri_support']['n_cases_label_outside_mri_bbox']} cases have reference label voxels outside the MRI nonzero bounding box (would be clipped by v2 cropping)."
        )
    if compatibility["compatibility_checks"]["atlas_and_geometry"]["atlas_shape_differs_from_brats2024_182x218x182"]:
        unresolved_issues.append(
            "Native volume geometry differs from BraTS-GLI 2024 (182x218x182 MNI); atlas/registration shift must be evaluated before mixing."
        )
    if duplicates["n_exact_t1c_cross_patient_groups"] > 0:
        unresolved_issues.append(
            f"{duplicates['n_exact_t1c_cross_patient_groups']} exact cross-patient T1c duplicate groups detected — must be resolved before any patient-grouped splitting."
        )
    if duplicates["n_near_dup_cross_patient_flags"] > 0:
        unresolved_issues.append(
            f"{duplicates['n_near_dup_cross_patient_flags']} cross-patient near-duplicate T1c flags detected — require visual review."
        )

    return {
        "audit_schema_version": MU_GLIOMA_AUDIT_SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "audit_scope": {
            "is_partial_audit": is_partial_audit,
            "scope_label": "PARTIAL_DEBUG_AUDIT_NOT_FULL_COHORT" if is_partial_audit else "FULL_COHORT_AUDIT",
            "n_audited_cases": n_audited,
            "n_total_inventory_cases": n_total_inv,
            "n_unaudited_cases": n_unaudited,
            "max_cases_limit": max_cases_limit,
        },
        "no_overall_pass_policy": (
            "Independent status dimensions are intentionally reported separately. "
            "Unresolved provenance, unresolved cohort overlap, or partial MAX_CASES_DEBUG runs "
            "are NEVER collapsed into an overall PASS or implied full-cohort verification."
        ),
        "independent_statuses": {
            "audit_scope": "partial_debug_audit_not_full_cohort" if is_partial_audit else "full_cohort_audited",
            "file_integrity": file_integrity_status,
            "completeness": completeness_status,
            "label_compatibility": label_compat_status,
            "provenance_verification": provenance_status,
            "brats_overlap": overlap_status,
        },
        "usability_recommendation": {
            "n_usable_cases": len(usable_cases),
            "n_usable_patients": len(usable_patients),
            "n_non_usable_cases": len(non_usable_cases),
            "usable_case_keys": usable_cases,
            "non_usable_cases_sample": non_usable_cases[:50],
            "note": (
                "Usability reflects technical 5-file completeness, readability, finite non-empty MRI, "
                "within-case geometry alignment, and integer 0..4 masks only — NOT verified official "
                "provenance or BraTS independence."
            ),
        },
        "unresolved_issues": unresolved_issues,
        "proposed_evaluation_design": {
            "splits_created": False,
            "training_protocol_modified": False,
            "recommended_use_before_overlap_resolution": (
                "Keep MU-Glioma-Post strictly isolated from existing BraTS-GLI 2024 training and held-out "
                "outer-test patients. First evaluate existing BraTS-trained models (e.g., M3E) zero-shot or "
                "as an external domain-shift benchmark (if atlas/preprocessing checks pass)."
            ),
            "proposed_patient_grouped_cv_design": (
                "If later approved for standalone MU-Glioma-Post development after resolving provenance, "
                "exact duplicates, and any outside-bbox annotations: use patient-grouped 5-fold cross-validation "
                "(all Timepoint_* visits of each PatientID_* strictly in the same fold), stratified by "
                "(1) patient visit count bucket, (2) NETC presence, (3) ET presence, and (4) RC presence, "
                "with a locked inner-val / outer-test protocol mirroring CranioVision Milestone 2A."
            ),
        },
    }


def export_mu_glioma_audit_artifacts(
    *,
    out_dir: Path,
    provenance: Mapping[str, Any],
    inventory: Mapping[str, Any],
    audit_run: Mapping[str, Any],
    agg: Mapping[str, Any],
    duplicates: Mapping[str, Any],
    compatibility: Mapping[str, Any],
    final_report: Mapping[str, Any],
) -> Dict[str, str]:
    """Write private audit JSON/CSV artifacts under git-ignored outputs/ directory."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Per-case tabular CSV (lightweight, easy to inspect in pandas/charts without re-reading NIfTIs)
    case_csv = out_dir / "mu_glioma_case_inventory.csv"
    fieldnames = [
        "case_key",
        "patient_id",
        "timepoint_id",
        "is_complete_5file",
        "is_usable_case",
        "shape",
        "spacing_mm",
        "axcodes",
        "all_aligned",
        "integer_mask",
        "unexpected_labels",
        "voxels_netc",
        "voxels_snfh",
        "voxels_et",
        "voxels_rc",
        "vol_netc_cm3",
        "vol_snfh_cm3",
        "vol_et_cm3",
        "vol_rc_cm3",
        "vol_tc_cm3",
        "vol_wt_cm3",
        "comp_netc",
        "comp_snfh",
        "comp_et",
        "comp_rc",
        "out_mri_nz_vox",
        "out_mri_bbox_vox",
        "t1c_max_to_p995",
        "t1c_nz_frac",
        "t1c_content_sha256",
        "seg_content_sha256",
        "n_issues",
        "issues",
    ]
    with case_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in audit_run["case_records"]:
            pg = r["primary_geometry"]
            al = r["alignment"]
            ss = r["seg_stats"]
            pl = ss.get("per_label", {})
            cm = ss.get("composites", {})
            osup = ss.get("outside_mri_support", {})
            t1c_m = r["modality_stats"].get("t1c", {})
            w.writerow(
                {
                    "case_key": r["case_key"],
                    "patient_id": r["patient_id"],
                    "timepoint_id": r["timepoint_id"],
                    "is_complete_5file": int(r["is_complete_5file"]),
                    "is_usable_case": int(r["is_usable_case"]),
                    "shape": "x".join(map(str, pg["shape"])) if pg.get("shape") else "",
                    "spacing_mm": "x".join(f"{x:.3f}" for x in pg["spacing_mm"]) if pg.get("spacing_mm") else "",
                    "axcodes": pg.get("axcodes") or "",
                    "all_aligned": int(
                        al["all_shapes_match"]
                        and al["all_spacings_match"]
                        and al["all_orientations_match"]
                        and al["all_affines_match"]
                    ),
                    "integer_mask": int(bool(ss.get("integer_compatible", False))),
                    "unexpected_labels": ",".join(map(str, ss.get("unexpected_labels", []))),
                    "voxels_netc": pl.get("NETC", {}).get("voxels", 0),
                    "voxels_snfh": pl.get("SNFH", {}).get("voxels", 0),
                    "voxels_et": pl.get("ET", {}).get("voxels", 0),
                    "voxels_rc": pl.get("RC", {}).get("voxels", 0),
                    "vol_netc_cm3": pl.get("NETC", {}).get("volume_cm3", 0.0),
                    "vol_snfh_cm3": pl.get("SNFH", {}).get("volume_cm3", 0.0),
                    "vol_et_cm3": pl.get("ET", {}).get("volume_cm3", 0.0),
                    "vol_rc_cm3": pl.get("RC", {}).get("volume_cm3", 0.0),
                    "vol_tc_cm3": cm.get("TC", {}).get("volume_cm3", 0.0),
                    "vol_wt_cm3": cm.get("WT", {}).get("volume_cm3", 0.0),
                    "comp_netc": pl.get("NETC", {}).get("n_components", 0),
                    "comp_snfh": pl.get("SNFH", {}).get("n_components", 0),
                    "comp_et": pl.get("ET", {}).get("n_components", 0),
                    "comp_rc": pl.get("RC", {}).get("n_components", 0),
                    "out_mri_nz_vox": osup.get("label_voxels_outside_mri_nonzero_total", 0),
                    "out_mri_bbox_vox": osup.get("label_voxels_outside_mri_bbox_total", 0),
                    "t1c_max_to_p995": t1c_m.get("max_to_p995_ratio", ""),
                    "t1c_nz_frac": t1c_m.get("nonzero_fraction", ""),
                    "t1c_content_sha256": r.get("content_hashes", {}).get("t1c", ""),
                    "seg_content_sha256": r.get("content_hashes", {}).get("seg", ""),
                    "n_issues": len(r["issues"]),
                    "issues": ";".join(r["issues"]),
                }
            )

    # 2. Compact full JSON summary (excludes bulky 512-dim perceptual vectors so it stays fast to reload)
    compact_cases = [{k: v for k, v in r.items() if k != "t1c_perceptual_sig"} for r in audit_run["case_records"]]
    summary_payload = {
        "provenance": provenance,
        "inventory_summary": {k: v for k, v in inventory.items() if k != "cases"},
        "audit_run_stats": {k: v for k, v in audit_run.items() if k != "case_records"},
        "cohort_aggregates": agg,
        "duplicates": duplicates,
        "compatibility_and_overlap": compatibility,
        "final_report": final_report,
        "case_records": compact_cases,
    }
    summary_json = out_dir / "mu_glioma_audit_summary.json"
    summary_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    return {
        "case_inventory_csv": str(case_csv),
        "audit_summary_json": str(summary_json),
    }


__all__ = [
    "CRANIOVISION_V2_REFERENCE_CONTRACT",
    "KAGGLE_MIRROR_METADATA",
    "MU_GLIOMA_AUDIT_SCHEMA_VERSION",
    "MRI_MODALITIES",
    "REQUIRED_ROLES",
    "aggregate_cohort_statistics",
    "analyze_duplicates_and_near_duplicates",
    "assess_v2_compatibility_and_overlap",
    "audit_single_mu_case",
    "build_mu_glioma_final_report",
    "classify_mu_nifti_role",
    "collect_mu_glioma_provenance",
    "discover_mu_glioma_post_root",
    "export_mu_glioma_audit_artifacts",
    "inventory_mu_glioma_post_dataset",
    "run_mu_glioma_post_case_audit",
]
