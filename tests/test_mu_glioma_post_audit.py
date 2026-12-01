"""
CranioVision — Focused Synthetic/Local Tests for Isolated MU-Glioma-Post CPU Audit.

Uses small synthetic NIfTI volumes in tmp_path — does NOT download MU-Glioma-Post,
does NOT claim full Kaggle execution locally, and verifies:
  1. Nested PatientID_*/Timepoint_* auto-discovery, role classification, and
     incomplete/extra/duplicate-role inventory reporting.
  2. Provenance & authenticity discipline: reports 'official equivalence unverified'
     by default, and verifies checksum matching/mismatch when an official manifest
     is supplied.
  3. File/geometry integrity, sform/qform mismatch detection, non-integer and
     unexpected label reporting (no silent repair/remapping), outside-MRI-support
     annotation detection, compression-independent exact duplicates (different
     gzip levels), and near-duplicate review flagging.
  4. Resumable per-case cache reuse and cache invalidation on input change.
  5. Compatibility vs CranioVision v2 contract parity, unresolved BraTS overlap
     guardrail, strictly separated final-report statuses (never collapsed to PASS).
  6. Separated chart & reference overlay rendering + selectable case inspector.
  7. Clean tracked Kaggle notebook syntax and hygiene (0 outputs, 0 exec counts).
"""
from __future__ import annotations

import ast
import gzip
import hashlib
import json
import shutil
from pathlib import Path
from typing import Dict, Tuple

import nibabel as nib
import numpy as np
import pytest

from src.cranovision.analysis.mu_glioma_post_audit import (
    CRANIOVISION_V2_REFERENCE_CONTRACT,
    aggregate_cohort_statistics,
    analyze_duplicates_and_near_duplicates,
    assess_v2_compatibility_and_overlap,
    build_mu_glioma_final_report,
    classify_mu_nifti_role,
    collect_mu_glioma_provenance,
    discover_mu_glioma_post_root,
    export_mu_glioma_audit_artifacts,
    inventory_mu_glioma_post_dataset,
    run_mu_glioma_post_case_audit,
)
from src.cranovision.analysis.mu_glioma_post_viz import (
    inspect_mu_glioma_case,
    plot_mu_class_prevalence_and_volumes,
    plot_mu_geometry_and_intensity_outliers,
    plot_mu_glioma_triplanar_reference_overlay,
    plot_mu_patient_visit_distribution,
    plot_mu_tiny_regions_and_components,
    select_mu_glioma_overlay_examples,
)
from src.cranovision.data.labels_v2 import LABEL_DEFINITIONS_V2
from src.cranovision.data.preprocessing_v2 import DEFAULT_PREPROCESS_CONFIG_V2, preprocessing_spec_v2

REPO_ROOT = Path(__file__).resolve().parents[1]
MU_AUDIT_NB = REPO_ROOT / "research" / "audit" / "mu_glioma_post_kaggle_cpu_audit.ipynb"
BRATS_MANIFEST = REPO_ROOT / "data" / "splits" / "brats_gli_2024_5fold_patient_grouped_v1.json"


def _save_nii(path: Path, data: np.ndarray, affine: np.ndarray, *, qform: np.ndarray | None = None) -> None:
    img = nib.Nifti1Image(data, affine)
    img.set_sform(affine, code=1)
    img.set_qform(qform if qform is not None else affine, code=1)
    nib.save(img, str(path))


def _build_synthetic_mu_tree(base: Path) -> Tuple[Path, Dict[str, Path]]:
    """Build a small nested PatientID_*/Timepoint_* synthetic tree covering edge cases."""
    root = base / "nested_kaggle_mount" / "MU-Glioma-Post"
    aff_sri = np.diag([-1.0, -1.0, 1.0, 1.0])  # LPS, 1mm isotropic
    rng = np.random.default_rng(42)

    def _make_brain(shape=(32, 32, 24), scale=100.0) -> np.ndarray:
        vol = np.zeros(shape, dtype=np.float32)
        vol[6:26, 6:26, 4:20] = (scale + rng.normal(0.0, 10.0, size=(20, 20, 16))).clip(1.0, None)
        return vol

    # Case 1: PatientID_0001 / Timepoint_1 — Clean 4-class case
    c1 = root / "PatientID_0001" / "Timepoint_1"
    c1.mkdir(parents=True)
    b1 = _make_brain()
    for mod, mult in (("t1n", 1.0), ("t1c", 1.2), ("t2w", 0.9), ("t2f", 1.1)):
        _save_nii(c1 / f"PatientID_0001_Timepoint_1_brain_{mod}.nii.gz", b1 * mult, aff_sri)
    seg1 = np.zeros((32, 32, 24), dtype=np.uint8)
    seg1[10:14, 10:14, 8:12] = 1  # NETC (64 vox)
    seg1[8:20, 8:20, 6:16] = np.where(seg1[8:20, 8:20, 6:16] == 0, 2, seg1[8:20, 8:20, 6:16])  # SNFH
    seg1[14:17, 14:17, 10:13] = 3  # ET (27 vox -> tiny < 50)
    seg1[18:22, 18:22, 10:14] = 4  # RC (64 vox)
    _save_nii(c1 / "PatientID_0001_Timepoint_1_tumorMask.nii.gz", seg1, aff_sri)

    # Case 2: PatientID_0001 / Timepoint_2 — RC only (no NETC), label voxel outside MRI bbox
    c2 = root / "PatientID_0001" / "Timepoint_2"
    c2.mkdir(parents=True)
    b2 = _make_brain(scale=120.0)
    for mod, mult in (("t1n", 1.0), ("t1c", 1.3), ("t2w", 0.8), ("t2f", 1.05)):
        _save_nii(c2 / f"PatientID_0001_Timepoint_2_brain_{mod}.nii.gz", b2 * mult, aff_sri)
    seg2 = np.zeros((32, 32, 24), dtype=np.uint8)
    seg2[12:18, 12:18, 8:14] = 4  # RC
    seg2[10:14, 18:22, 8:12] = 2  # SNFH
    seg2[0, 0, 0] = 2  # Deliberately outside MRI nonzero bbox (6:26, 6:26, 4:20)
    _save_nii(c2 / "PatientID_0001_Timepoint_2_tumorMask.nii.gz", seg2, aff_sri)

    # Case 3: PatientID_0002 / Timepoint_1 — Exact content duplicate of Case 1 T1c with different gzip compression!
    c3 = root / "PatientID_0002" / "Timepoint_1"
    c3.mkdir(parents=True)
    for mod, mult in (("t1n", 1.0), ("t1c", 1.2), ("t2w", 0.9), ("t2f", 1.1)):
        raw_nii = c3 / f"tmp_{mod}.nii"
        _save_nii(raw_nii, b1 * mult, aff_sri)
        # Recompress with different compresslevel=1 so raw file SHA-256 differs while content SHA-256 matches!
        with raw_nii.open("rb") as fin, gzip.open(c3 / f"PatientID_0002_Timepoint_1_brain_{mod}.nii.gz", "wb", compresslevel=1) as fout:
            shutil.copyfileobj(fin, fout)
        raw_nii.unlink()
    _save_nii(c3 / "PatientID_0002_Timepoint_1_tumorMask.nii.gz", seg1, aff_sri)

    # Case 4: PatientID_0003 / Timepoint_1 — Unexpected label (5), sform/qform mismatch, missing t2w
    c4 = root / "PatientID_0003" / "Timepoint_1"
    c4.mkdir(parents=True)
    b4 = _make_brain(scale=90.0)
    qform_bad = aff_sri.copy()
    qform_bad[0, 3] = 5.0
    for mod in ("t1n", "t1c", "t2f"):  # intentionally omit t2w
        _save_nii(c4 / f"PatientID_0003_Timepoint_1_brain_{mod}.nii.gz", b4, aff_sri, qform=qform_bad if mod == "t1c" else None)
    seg4 = np.zeros((32, 32, 24), dtype=np.uint8)
    seg4[10:13, 10:13, 8:11] = 5  # Unexpected label 5 (must be flagged, NOT remapped!)
    _save_nii(c4 / "PatientID_0003_Timepoint_1_tumorMask.nii.gz", seg4, aff_sri)

    # Case 5: PatientID_0004 / Timepoint_1 — Near-duplicate of Case 1 T1c (slight noise) + multi-component NETC
    c5 = root / "PatientID_0004" / "Timepoint_1"
    c5.mkdir(parents=True)
    b5 = b1 + rng.normal(0.0, 0.5, size=b1.shape).astype(np.float32) * (b1 > 0)
    for mod, mult in (("t1n", 1.0), ("t1c", 1.2), ("t2w", 0.9), ("t2f", 1.1)):
        _save_nii(c5 / f"PatientID_0004_Timepoint_1_brain_{mod}.nii.gz", b5 * mult, aff_sri)
    seg5 = np.zeros((32, 32, 24), dtype=np.uint8)
    seg5[8:10, 8:10, 6:8] = 1
    seg5[18:20, 18:20, 14:16] = 1  # 2 disconnected NETC components
    seg5[12:16, 12:16, 8:12] = 3
    _save_nii(c5 / "PatientID_0004_Timepoint_1_tumorMask.nii.gz", seg5, aff_sri)

    return root, {"c1": c1, "c2": c2, "c3": c3, "c4": c4, "c5": c5}


def test_v2_reference_contract_matches_live_preprocessing_v2() -> None:
    """Verify the isolated read-only contract snapshot stays synchronized with preprocessing_v2."""
    live = preprocessing_spec_v2(DEFAULT_PREPROCESS_CONFIG_V2)
    ref = CRANIOVISION_V2_REFERENCE_CONTRACT
    assert ref["preprocessing_version"] == live["preprocessing_version"]
    assert ref["label_schema_version"] == live["label_schema_version"]
    assert ref["channel_order"] == live["channel_order"]
    assert ref["target_spacing_mm"] == live["spacing_mm"]
    assert ref["min_spatial_size"] == live["config"]["min_spatial_size"]
    assert ref["pad_divisor"] == live["config"]["pad_divisor"]
    for idx, code in ref["label_values"].items():
        assert LABEL_DEFINITIONS_V2[idx].code == code


def test_role_classifier_handles_mu_and_brats_naming() -> None:
    assert classify_mu_nifti_role("PatientID_0003_Timepoint_1_brain_t1n.nii.gz") == "t1n"
    assert classify_mu_nifti_role("PatientID_0003_Timepoint_1_brain_t1c.nii.gz") == "t1c"
    assert classify_mu_nifti_role("PatientID_0003_Timepoint_1_brain_t2w.nii.gz") == "t2w"
    assert classify_mu_nifti_role("PatientID_0003_Timepoint_1_brain_t2f.nii.gz") == "t2f"
    assert classify_mu_nifti_role("PatientID_0003_Timepoint_1_tumorMask.nii.gz") == "seg"
    assert classify_mu_nifti_role("sub-01_flair.nii.gz") == "t2f"
    assert classify_mu_nifti_role("notes.txt") is None


def test_end_to_end_synthetic_audit_cache_duplicates_and_separated_report(tmp_path: Path) -> None:
    root, _dirs = _build_synthetic_mu_tree(tmp_path)
    out_dir = tmp_path / "audit_out"
    cache_dir = out_dir / "cache"
    fig_dir = out_dir / "figures"

    # 1. Auto-discovery from parent directory
    disc = discover_mu_glioma_post_root(explicit_root=tmp_path)
    assert Path(disc["dataset_root"]) == root.resolve()
    assert disc["detected_patient_dirs"] == 4
    assert disc["detected_timepoint_dirs"] == 5

    # 2. Provenance without official manifest -> explicitly 'official equivalence unverified'
    prov = collect_mu_glioma_provenance(disc, kaggle_version_hint="synthetic_v1")
    assert prov["provenance_status"] == "official_equivalence_unverified"
    assert "official equivalence unverified" in prov["official_equivalence_label"].lower()

    # Provenance with matching manifest -> verified_against_supplied_manifest
    sample_file = root / "PatientID_0001" / "Timepoint_1" / "PatientID_0001_Timepoint_1_tumorMask.nii.gz"
    sample_sha = hashlib.sha256(sample_file.read_bytes()).hexdigest()
    manifest_p = tmp_path / "official_manifest.json"
    manifest_p.write_text(
        json.dumps({"PatientID_0001/Timepoint_1/PatientID_0001_Timepoint_1_tumorMask.nii.gz": sample_sha}),
        encoding="utf-8",
    )
    prov_verified = collect_mu_glioma_provenance(disc, official_manifest_path=manifest_p)
    assert prov_verified["provenance_status"] == "verified_against_supplied_manifest"

    # 3. Inventory
    inv = inventory_mu_glioma_post_dataset(disc)
    assert inv["counts"]["n_patient_folders"] == 4
    assert inv["counts"]["n_timepoint_folders"] == 5
    assert inv["counts"]["n_complete_5file_cases"] == 4
    assert inv["counts"]["n_incomplete_cases"] == 1
    assert inv["clinical_spreadsheets"]["present"] is False
    assert len(inv["clinical_spreadsheets"]["cannot_assess_without_clinical_spreadsheets"]) >= 4

    # 4. Run audit once (all computed), then resume (all cache hits!)
    run1 = run_mu_glioma_post_case_audit(inv, cache_dir=cache_dir, dataset_version_hint="synthetic_v1", progress_every=0)
    assert run1["n_computed"] == 5 and run1["n_cache_hits"] == 0
    run2 = run_mu_glioma_post_case_audit(inv, cache_dir=cache_dir, dataset_version_hint="synthetic_v1", progress_every=0)
    assert run2["n_computed"] == 0 and run2["n_cache_hits"] == 5

    # Cache invalidates when dataset_version_hint changes
    run3 = run_mu_glioma_post_case_audit(inv, cache_dir=cache_dir, dataset_version_hint="synthetic_v2", progress_every=0)
    assert run3["n_computed"] == 5 and run3["n_cache_hits"] == 0

    agg = aggregate_cohort_statistics(run2["case_records"])
    assert agg["n_usable_cases"] == 4
    assert agg["n_non_usable_cases"] == 1
    assert agg["label_integrity"]["n_unexpected_label_cases"] == 1
    assert agg["geometry_distributions"]["n_sform_qform_mismatch_cases"] == 1
    assert agg["outside_mri_support"]["n_cases_label_outside_mri_bbox"] == 1
    assert agg["outside_mri_support"]["total_voxels_outside_mri_bbox_per_class"]["SNFH"] == 1

    # Compression-independent exact duplicate & near-duplicate flag checks
    dups = analyze_duplicates_and_near_duplicates(run2["case_records"], near_dup_cosine_threshold=0.99)
    assert dups["n_exact_t1c_dup_groups"] == 1
    assert dups["n_exact_t1c_cross_patient_groups"] == 1
    assert dups["n_near_dup_cross_patient_flags"] >= 1

    # 5. Compatibility & BraTS overlap + Final report separated statuses
    compat = assess_v2_compatibility_and_overlap(
        run2["case_records"],
        agg,
        brats_manifest_path=BRATS_MANIFEST if BRATS_MANIFEST.is_file() else None,
    )
    assert compat["compatibility_checks"]["foreground_cropping_and_padding"]["status"] == "incompatible_silent_annotation_loss_risk"
    assert compat["brats_cohort_overlap"]["status"] == "unresolved_possible_overlap"

    report = build_mu_glioma_final_report(
        provenance=prov,
        inventory=inv,
        audit_run=run2,
        agg=agg,
        duplicates=dups,
        compatibility=compat,
    )
    statuses = report["independent_statuses"]
    assert statuses["provenance_verification"] == "official_equivalence_unverified"
    assert statuses["brats_overlap"] == "unresolved_possible_overlap"
    assert statuses["label_compatibility"] == "incompatible_labels_detected"
    assert statuses["completeness"] == "partial_incomplete_timepoints_present"
    assert report["proposed_evaluation_design"]["splits_created"] is False
    assert report["proposed_evaluation_design"]["training_protocol_modified"] is False

    # 6. Export cached summary & verify pure-cache charts + overlays + case inspector
    exported = export_mu_glioma_audit_artifacts(
        out_dir=out_dir,
        provenance=prov,
        inventory=inv,
        audit_run=run2,
        agg=agg,
        duplicates=dups,
        compatibility=compat,
        final_report=report,
    )
    summary = json.loads(Path(exported["audit_summary_json"]).read_text(encoding="utf-8"))
    for p in (
        plot_mu_patient_visit_distribution(summary, output_path=fig_dir / "f1.png"),
        plot_mu_class_prevalence_and_volumes(summary, output_path=fig_dir / "f2.png"),
        plot_mu_tiny_regions_and_components(summary, output_path=fig_dir / "f3.png"),
        plot_mu_geometry_and_intensity_outliers(summary, output_path=fig_dir / "f4.png"),
    ):
        assert Path(p).is_file() and Path(p).stat().st_size > 10_000

    sels = select_mu_glioma_overlay_examples(summary)
    assert len(sels) >= 3
    by_k = {r["case_key"]: r for r in summary["case_records"]}
    ov_meta = plot_mu_glioma_triplanar_reference_overlay(
        by_k[sels[0]["case_key"]],
        output_path=fig_dir / "ov0.png",
        category_label=sels[0]["category"],
        focus_label=sels[0]["focus_label"],
    )
    assert Path(ov_meta["output_path"]).stat().st_size > 10_000

    insp = inspect_mu_glioma_case(summary, case_key="PatientID_0001/Timepoint_1", output_dir=fig_dir)
    assert insp["case_key"] == "PatientID_0001/Timepoint_1"
    assert Path(insp["overlay"]["output_path"]).stat().st_size > 10_000


def test_mu_glioma_kaggle_notebook_is_clean_ast_valid_and_cpu_only() -> None:
    assert MU_AUDIT_NB.is_file()
    nb = json.loads(MU_AUDIT_NB.read_text(encoding="utf-8"))
    assert sum(len(c.get("outputs", [])) for c in nb["cells"]) == 0
    assert sum(1 for c in nb["cells"] if c.get("execution_count") is not None) == 0
    all_src = ""
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            src = "".join(c["source"])
            ast.parse(src, filename=f"cell_{i}")
            all_src += "\n" + src
    assert "PINNED_COMMIT_SHA" in all_src
    assert "discover_mu_glioma_post_root" in all_src
    assert "inspect_mu_glioma_case" in all_src
    assert "torch.cuda" not in all_src
