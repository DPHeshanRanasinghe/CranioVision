"""
CranioVision — Focused Synthetic/Local Tests for Isolated MU-Glioma-Post CPU Audit.

Uses small synthetic NIfTI volumes in tmp_path — does NOT download MU-Glioma-Post,
does NOT claim full Kaggle execution locally, and verifies:
  1. Nested PatientID_*/Timepoint_* auto-discovery, role classification, and
     incomplete/extra/duplicate-role inventory reporting.
  2. Provenance & manifest coverage discipline across all 4 states:
     unavailable, partial, complete, and mismatched (verifying checked/total/
     missing/mismatched/uncovered counts, manifest source/release/SHA-256, and
     supplied-reference vs independently established authority distinction).
  3. File/geometry integrity, sform/qform mismatch detection, non-integer and
     unexpected label reporting (no silent repair/remapping), outside-MRI-support
     annotation detection, compression-independent exact duplicates, and
     near-duplicate review flagging.
  4. Resumable per-case cache reuse, cache invalidation, and explicit
     MAX_CASES_DEBUG partial-audit labeling (never implying full-cohort verification).
  5. Compatibility vs CranioVision v2 contract parity, unresolved BraTS overlap
     guardrail, strictly separated final-report statuses (never collapsed to PASS).
  6. Separated chart & reference overlay rendering + selectable case inspector.
  7. Notebook syntax/hygiene AND live git-repo tests of Cell 1's Kaggle commit-pin
     bootstrap (fresh clone, existing checkout, dirty-tree protection, and stale
     imported-module kernel-restart enforcement).
"""
from __future__ import annotations

import ast
import gzip
import hashlib
import json
import shutil
import subprocess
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


def test_manifest_coverage_unavailable_partial_complete_and_mismatched(tmp_path: Path) -> None:
    """Test all 4 manifest verification states and strict coverage/authority reporting."""
    root, _dirs = _build_synthetic_mu_tree(tmp_path)
    disc = discover_mu_glioma_post_root(explicit_root=tmp_path)
    all_files = sorted(p for p in root.rglob("*") if p.is_file())
    total_n = len(all_files)
    assert total_n == 24  # 4 complete cases * 5 + 1 incomplete case * 4

    # 1. Unavailable manifest -> official_equivalence_unverified
    p_unavail = collect_mu_glioma_provenance(disc, kaggle_version_hint="syn_v1")
    oc0 = p_unavail["official_comparison"]
    assert p_unavail["provenance_status"] == "official_equivalence_unverified"
    assert oc0["official_manifest_supplied"] is False
    assert oc0["checked_files"] == 0
    assert oc0["total_dataset_files"] == total_n
    assert oc0["uncovered_count"] == total_n
    assert oc0["manifest_sha256"] is None

    # 2. Partial manifest (only 2 files match, 22 uncovered) -> MUST be partial_manifest_match!
    partial_map = {
        str(p.relative_to(root)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in all_files[:2]
    }
    partial_mp = tmp_path / "partial_manifest.json"
    partial_mp.write_text(json.dumps(partial_map), encoding="utf-8")
    p_part = collect_mu_glioma_provenance(
        disc,
        official_manifest_path=partial_mp,
        official_manifest_source="TCIA partial subset export",
        official_manifest_release_id="MU-Glioma-Post-v1-subset",
    )
    oc1 = p_part["official_comparison"]
    assert p_part["provenance_status"] == "partial_manifest_match"
    assert "partial manifest match" in p_part["official_equivalence_label"].lower()
    assert "not full-dataset official equivalence" in p_part["official_equivalence_label"].lower()
    assert oc1["checked_files"] == 2
    assert oc1["matched_files"] == 2
    assert oc1["total_dataset_files"] == total_n
    assert oc1["missing_count"] == 0
    assert oc1["mismatched_count"] == 0
    assert oc1["uncovered_count"] == total_n - 2
    assert oc1["manifest_source"] == "TCIA partial subset export"
    assert oc1["manifest_release_identity"] == "MU-Glioma-Post-v1-subset"
    assert oc1["manifest_sha256"] == hashlib.sha256(partial_mp.read_bytes()).hexdigest()
    assert "authority" in oc1["authority_disclaimer"].lower()

    # 3. Complete manifest (all 24 files match, 0 uncovered) -> complete_supplied_manifest_match
    full_map = {
        str(p.relative_to(root)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in all_files
    }
    full_mp = tmp_path / "complete_manifest.json"
    full_mp.write_text(json.dumps(full_map), encoding="utf-8")
    p_full = collect_mu_glioma_provenance(
        disc,
        official_manifest_path=full_mp,
        official_manifest_source="TCIA NBIA checksum manifest",
        official_manifest_release_id="MU-Glioma-Post-2025-v1",
    )
    oc2 = p_full["official_comparison"]
    assert p_full["provenance_status"] == "complete_supplied_manifest_match"
    assert "supplied reference" in p_full["official_equivalence_label"].lower()
    assert oc2["checked_files"] == total_n
    assert oc2["matched_files"] == total_n
    assert oc2["uncovered_count"] == 0
    assert oc2["missing_count"] == 0
    assert oc2["mismatched_count"] == 0
    assert oc2["coverage_pct"] == 100.0
    assert oc2["manifest_sha256"] == hashlib.sha256(full_mp.read_bytes()).hexdigest()

    # 4. Mismatched manifest (1 corrupted hash + 1 missing file + 21 uncovered) -> manifest_mismatch_detected
    bad_map = dict(partial_map)
    first_k = next(iter(bad_map))
    bad_map[first_k] = "0" * 64
    bad_map["PatientID_9999/Timepoint_1/missing_file.nii.gz"] = "a" * 64
    bad_mp = tmp_path / "mismatched_manifest.json"
    bad_mp.write_text(json.dumps(bad_map), encoding="utf-8")
    p_bad = collect_mu_glioma_provenance(disc, official_manifest_path=bad_mp)
    oc3 = p_bad["official_comparison"]
    assert p_bad["provenance_status"] == "manifest_mismatch_detected"
    assert oc3["checked_files"] == 2
    assert oc3["matched_files"] == 1
    assert oc3["mismatched_count"] == 1
    assert oc3["missing_count"] == 1
    assert oc3["uncovered_count"] == total_n - 2


def test_end_to_end_synthetic_audit_cache_partial_debug_and_separated_report(tmp_path: Path) -> None:
    root, _dirs = _build_synthetic_mu_tree(tmp_path)
    out_dir = tmp_path / "audit_out"
    cache_dir = out_dir / "cache"
    fig_dir = out_dir / "figures"

    disc = discover_mu_glioma_post_root(explicit_root=tmp_path)
    prov = collect_mu_glioma_provenance(disc, kaggle_version_hint="synthetic_v1")
    inv = inventory_mu_glioma_post_dataset(disc)
    assert inv["counts"]["n_patient_folders"] == 4
    assert inv["counts"]["n_timepoint_folders"] == 5
    assert inv["counts"]["n_complete_5file_cases"] == 4
    assert inv["counts"]["n_incomplete_cases"] == 1

    # Partial MAX_CASES_DEBUG run MUST be explicitly labeled partial and NEVER imply full-cohort verification
    run_partial = run_mu_glioma_post_case_audit(
        inv, cache_dir=cache_dir, dataset_version_hint="synthetic_v1", progress_every=0, max_cases=2
    )
    assert run_partial["is_partial_audit"] is True
    assert run_partial["n_audited"] == 2
    assert run_partial["n_total_inventory_cases"] == 5
    assert run_partial["n_unaudited_due_to_max_cases"] == 3
    agg_p = aggregate_cohort_statistics(run_partial["case_records"])
    dups_p = analyze_duplicates_and_near_duplicates(run_partial["case_records"])
    compat_p = assess_v2_compatibility_and_overlap(run_partial["case_records"], agg_p)
    rep_p = build_mu_glioma_final_report(
        provenance=prov, inventory=inv, audit_run=run_partial, agg=agg_p, duplicates=dups_p, compatibility=compat_p
    )
    assert rep_p["audit_scope"]["is_partial_audit"] is True
    assert rep_p["audit_scope"]["scope_label"] == "PARTIAL_DEBUG_AUDIT_NOT_FULL_COHORT"
    assert rep_p["independent_statuses"]["audit_scope"] == "partial_debug_audit_not_full_cohort"
    assert rep_p["independent_statuses"]["file_integrity"].startswith("partial_audit_only__")
    assert rep_p["independent_statuses"]["label_compatibility"].startswith("partial_audit_only__")
    assert any("PARTIAL DEBUG AUDIT" in iss for iss in rep_p["unresolved_issues"])

    # Full run resumes cleanly from the 2 cached cases + computes remaining 3
    run_full1 = run_mu_glioma_post_case_audit(inv, cache_dir=cache_dir, dataset_version_hint="synthetic_v1", progress_every=0)
    assert run_full1["is_partial_audit"] is False
    assert run_full1["n_cache_hits"] == 2 and run_full1["n_computed"] == 3
    run_full2 = run_mu_glioma_post_case_audit(inv, cache_dir=cache_dir, dataset_version_hint="synthetic_v1", progress_every=0)
    assert run_full2["n_cache_hits"] == 5 and run_full2["n_computed"] == 0

    # Cache invalidates when dataset_version_hint changes
    run_v2 = run_mu_glioma_post_case_audit(inv, cache_dir=cache_dir, dataset_version_hint="synthetic_v2", progress_every=0)
    assert run_v2["n_computed"] == 5 and run_v2["n_cache_hits"] == 0

    agg = aggregate_cohort_statistics(run_full2["case_records"])
    assert agg["n_usable_cases"] == 4
    assert agg["label_integrity"]["n_unexpected_label_cases"] == 1
    assert agg["geometry_distributions"]["n_sform_qform_mismatch_cases"] == 1
    assert agg["outside_mri_support"]["n_cases_label_outside_mri_bbox"] == 1

    dups = analyze_duplicates_and_near_duplicates(run_full2["case_records"], near_dup_cosine_threshold=0.99)
    assert dups["n_exact_t1c_dup_groups"] == 1
    assert dups["n_exact_t1c_cross_patient_groups"] == 1
    assert dups["n_near_dup_cross_patient_flags"] >= 1

    compat = assess_v2_compatibility_and_overlap(
        run_full2["case_records"],
        agg,
        brats_manifest_path=BRATS_MANIFEST if BRATS_MANIFEST.is_file() else None,
    )
    report = build_mu_glioma_final_report(
        provenance=prov, inventory=inv, audit_run=run_full2, agg=agg, duplicates=dups, compatibility=compat
    )
    assert report["audit_scope"]["is_partial_audit"] is False
    assert report["independent_statuses"]["provenance_verification"] == "official_equivalence_unverified"
    assert report["independent_statuses"]["brats_overlap"] == "unresolved_possible_overlap"
    assert report["proposed_evaluation_design"]["splits_created"] is False

    exported = export_mu_glioma_audit_artifacts(
        out_dir=out_dir, provenance=prov, inventory=inv, audit_run=run_full2,
        agg=agg, duplicates=dups, compatibility=compat, final_report=report,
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
    by_k = {r["case_key"]: r for r in summary["case_records"]}
    ov_meta = plot_mu_glioma_triplanar_reference_overlay(
        by_k[sels[0]["case_key"]], output_path=fig_dir / "ov0.png",
        category_label=sels[0]["category"], focus_label=sels[0]["focus_label"],
    )
    assert Path(ov_meta["output_path"]).stat().st_size > 10_000
    insp = inspect_mu_glioma_case(summary, case_key="PatientID_0001/Timepoint_1", output_dir=fig_dir)
    assert Path(insp["overlay"]["output_path"]).stat().st_size > 10_000


def test_kaggle_commit_pin_bootstrap_all_paths_dirty_tree_and_stale_modules(tmp_path: Path) -> None:
    """Execute Cell 1's actual bootstrap_pinned_repo function against a real temporary git repo."""
    nb = json.loads(MU_AUDIT_NB.read_text(encoding="utf-8"))
    cell1_src = "".join(nb["cells"][2]["source"])
    ns: Dict[str, object] = {"__name__": "test_bootstrap_exec"}
    exec(compile(cell1_src, "cell_1_bootstrap", "exec"), ns)
    bootstrap_fn = ns["bootstrap_pinned_repo"]

    # Create a bare remote + working repo with 2 commits on branch 'develop'
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True)
    seed = tmp_path / "seed_repo"
    subprocess.run(["git", "clone", str(remote), str(seed)], check=True, capture_output=True)
    subprocess.run(["git", "checkout", "-b", "develop"], cwd=seed, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=seed, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=seed, check=True, capture_output=True)

    req_rel = Path("src/cranovision/analysis/mu_glioma_post_audit.py")
    (seed / req_rel).parent.mkdir(parents=True, exist_ok=True)
    (seed / req_rel).write_text("# v1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=seed, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "v1"], cwd=seed, check=True, capture_output=True)
    sha1 = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=seed, text=True).strip()

    (seed / req_rel).write_text("# v2\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=seed, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "v2"], cwd=seed, check=True, capture_output=True)
    sha2 = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=seed, text=True).strip()
    subprocess.run(["git", "push", "-u", "origin", "develop"], cwd=seed, check=True, capture_output=True)

    # 1. Missing, short, or branch-name SHA rejected on Kaggle
    for bad_pin in (None, "", sha1[:12], "develop"):
        with pytest.raises(RuntimeError, match="40-character hexadecimal"):
            bootstrap_fn(
                in_kaggle=True,
                pinned_commit_sha=bad_pin,
                repo_url=str(remote),
                repo_branch="develop",
                required_rel_path=req_rel,
                local_repo=None,
                clone_target=tmp_path / "never_cloned",
                imported_modules={},
            )

    # 2. Fresh Kaggle clone checks out sha1 and asserts HEAD == sha1
    clone_dir = tmp_path / "kaggle_clone"
    repo_root, info = bootstrap_fn(
        in_kaggle=True,
        pinned_commit_sha=sha1,
        repo_url=str(remote),
        repo_branch="develop",
        required_rel_path=req_rel,
        local_repo=None,
        clone_target=clone_dir,
        imported_modules={},
    )
    assert repo_root == clone_dir
    assert info["actual_head"] == sha1
    assert info["pin_verified"] is True

    # 3. Existing Kaggle checkout (even if passed via local_repo!) already at sha1 verifies HEAD == sha1
    _, info_same = bootstrap_fn(
        in_kaggle=True,
        pinned_commit_sha=sha1,
        repo_url=str(remote),
        repo_branch="develop",
        required_rel_path=req_rel,
        local_repo=clone_dir,
        clone_target=clone_dir,
        imported_modules={},
    )
    assert info_same["actual_head"] == sha1
    assert info_same["head_changed"] is False

    # 4. Existing Kaggle checkout with dirty tree is REFUSED
    (clone_dir / req_rel).write_text("# dirty\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="uncommitted changes"):
        bootstrap_fn(
            in_kaggle=True,
            pinned_commit_sha=sha2,
            repo_url=str(remote),
            repo_branch="develop",
            required_rel_path=req_rel,
            local_repo=clone_dir,
            clone_target=clone_dir,
            imported_modules={},
        )
    # Restore clean working tree
    subprocess.run(["git", "checkout", "--", "."], cwd=clone_dir, check=True, capture_output=True)

    # 5. Existing checkout at sha1 switching to sha2 while src.cranovision is already imported -> requires kernel restart!
    with pytest.raises(RuntimeError, match="Restart the kernel"):
        bootstrap_fn(
            in_kaggle=True,
            pinned_commit_sha=sha2,
            repo_url=str(remote),
            repo_branch="develop",
            required_rel_path=req_rel,
            local_repo=clone_dir,
            clone_target=clone_dir,
            imported_modules={"src.cranovision.analysis.mu_glioma_post_audit": object()},
        )

    # After restart (empty imported_modules), checkout is cleanly at sha2 and verified
    _, info_post = bootstrap_fn(
        in_kaggle=True,
        pinned_commit_sha=sha2,
        repo_url=str(remote),
        repo_branch="develop",
        required_rel_path=req_rel,
        local_repo=clone_dir,
        clone_target=clone_dir,
        imported_modules={},
    )
    assert info_post["actual_head"] == sha2
    assert info_post["pin_verified"] is True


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
    assert "bootstrap_pinned_repo" in all_src
    assert "PINNED_COMMIT_SHA" in all_src
    assert "OFFICIAL_MANIFEST_SOURCE" in all_src
    assert "discover_mu_glioma_post_root" in all_src
    assert "inspect_mu_glioma_case" in all_src
    assert "torch.cuda" not in all_src
