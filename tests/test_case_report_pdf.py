"""Unit and real-case QA tests for backend.services.case_report_pdf."""
from __future__ import annotations

import base64
import json
import re
import zlib
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from backend.services.case_report_pdf import (
    DEFAULT_MODEL_SPECS,
    GradCAMReportEntry,
    ModelRunEntry,
    build_case_comparison_pdf,
    build_case_comparison_pdf_from_run,
)
from src.cranovision.data.labels_v2 import FOREGROUND_LABELS_V2, LABEL_DEFINITIONS_V2
from src.cranovision.training.metrics_v2 import evaluate_case_v2

import os

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_ROOT = Path(os.getenv("CRANIOVISION_ARTIFACT_ROOT", str(REPO_ROOT)))
QA_OUTPUT_DIR = REPO_ROOT / "outputs" / "workstation_v2_qa" / "pdf_qa"

REAL_CASE_ID = "BraTS-GLI-02194-103"
REAL_RAW_DIR = Path(
    os.getenv("CRANIOVISION_DATA_DIR", str(ARTIFACT_ROOT / "data" / "raw" / "BraTS2024_small_dataset"))
) / REAL_CASE_ID
REAL_PRED_PATHS = {
    "attention_unet": (
        ARTIFACT_ROOT
        / "outputs"
        / "m3e_kaggle_recovered"
        / "m3e_fold0_instancenorm_cew5_50ep"
        / "post_eval"
        / "best_checkpoint"
        / "predictions"
        / f"{REAL_CASE_ID}_pred_native.nii.gz"
    ),
    "nnunet": (
        ARTIFACT_ROOT
        / "outputs"
        / "nnunet_fold0_kaggle_recovered"
        / "outputs"
        / "nnunet_v2_fold0_pilot"
        / "nnUNet_results"
        / "Dataset501_CranioVisionBraTSF0"
        / "nnUNetTrainer_50epochs_SaveEveryEpoch__nnUNetPlans__3d_fullres"
        / "fold_0"
        / "validation"
        / f"{REAL_CASE_ID}.nii"
    ),
    "swin_unetr": (
        ARTIFACT_ROOT
        / "outputs"
        / "swin_unetr_tta_full_kaggle_recovered"
        / "outputs"
        / "swin_unetr_fold0_mirror_tta"
        / "native_preds_tta8"
        / f"{REAL_CASE_ID}_pred.nii.gz"
    ),
}
REAL_GRADCAM_M3E_DIR = REPO_ROOT / "outputs" / "gradcam_m3e_feasibility" / "heatmaps"
REAL_GRADCAM_NNUNET_DIR = REPO_ROOT / "outputs" / "gradcam_nnunet_feasibility" / "heatmaps"


def _unescape_pdf_literal(token: str) -> str:
    """Decode PDF string literal escapes (\\(, \\), \\\\, and octal escapes like \\267)."""
    token = re.sub(r"\\([0-7]{1,3})", lambda m: chr(int(m.group(1), 8)), token)
    return token.replace(r"\(", "(").replace(r"\)", ")").replace(r"\\", "\\")


def _extract_pdf_stream_chunks(pdf_bytes: bytes) -> list[str]:
    """Decode each ReportLab content stream individually (one per page + XObjects)."""
    decoded_pages: list[str] = []
    for match in re.finditer(rb"stream\r?\n(.*?)endstream", pdf_bytes, flags=re.DOTALL):
        raw = match.group(1).strip()
        decoded = None
        try:
            decoded = zlib.decompress(base64.a85decode(raw, adobe=True))
        except Exception:
            try:
                decoded = zlib.decompress(raw)
            except Exception:
                decoded = raw
        text = decoded.decode("latin-1", errors="ignore")
        # Extract literal PDF string tokens handling escaped parentheses \( and \)
        raw_tokens = re.findall(r"\(((?:\\.|[^\\()])*)\)", text)
        unescaped = [_unescape_pdf_literal(tok) for tok in raw_tokens]
        decoded_pages.append(" ".join(unescaped) + "\n" + text)
    return decoded_pages


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    return "\n".join(_extract_pdf_stream_chunks(pdf_bytes))


def _count_pdf_pages(pdf_bytes: bytes) -> int:
    return len(re.findall(rb"/Type\s*/Page\b(?!s)", pdf_bytes))


def _count_drawn_images(pdf_bytes: bytes) -> int:
    """Count total image draw invocations across all PDF page streams (handles ReportLab XObject dedup)."""
    count = 0
    for chunk in _extract_pdf_stream_chunks(pdf_bytes):
        count += len(re.findall(r"/FormXob\.\S+\s+Do\b|/Im\d+\s+Do\b", chunk))
    return count


def _count_embedded_images(pdf_bytes: bytes) -> int:
    return len(re.findall(rb"/Subtype\s*/Image\b", pdf_bytes))


def _make_synthetic_case(tmp_path: Path, case_id: str = "SYNTH-001") -> tuple[dict[str, Path], Path]:
    """Create a small 4-modality NIfTI stack + reference mask with ET, SNFH, and RC (NETC empty)."""
    shape = (24, 24, 20)
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    mri = np.zeros(shape, dtype=np.float32)
    mri[2:22, 2:22, 2:18] = 100.0
    mri[8:16, 8:16, 6:14] = 240.0

    mri_paths: dict[str, Path] = {}
    for mod in ("t1n", "t1c", "t2w", "t2f"):
        p = tmp_path / f"{case_id}-{mod}.nii.gz"
        nib.save(nib.Nifti1Image(mri, affine), str(p))
        mri_paths[mod] = p

    ref = np.zeros(shape, dtype=np.uint8)
    ref[9:15, 9:15, 7:13] = 3  # ET
    ref[6:18, 6:18, 6:14] = np.where(ref[6:18, 6:18, 6:14] == 0, 2, ref[6:18, 6:18, 6:14])  # SNFH
    ref[15:18, 9:13, 8:12] = 4  # RC
    # NETC (1) intentionally absent to exercise Both-Empty Dice 1.000 & HD95 —
    ref_path = tmp_path / f"{case_id}-seg.nii.gz"
    nib.save(nib.Nifti1Image(ref, affine), str(ref_path))
    return mri_paths, ref_path


def _build_result_dict(pred_path: Path, ref_path: Path | None, case_id: str, sha256: str) -> dict:
    nii = nib.load(str(pred_path))
    mask = np.asarray(nii.dataobj)
    voxel_ml = abs(float(np.linalg.det(nii.affine[:3, :3]))) / 1000.0
    classes = [
        {
            "value": val,
            "code": LABEL_DEFINITIONS_V2[val].code,
            "name": LABEL_DEFINITIONS_V2[val].name,
            "color": LABEL_DEFINITIONS_V2[val].hex_color,
            "volume_ml": float(np.count_nonzero(mask == val) * voxel_ml),
        }
        for val in FOREGROUND_LABELS_V2
    ]
    res = {
        "shape": [int(x) for x in nii.shape[:3]],
        "spacing_mm": [float(x) for x in nib.affines.voxel_sizes(nii.affine)[:3]],
        "orientation": list(nib.aff2axcodes(nii.affine)),
        "device": "cpu",
        "checkpoint_sha256": sha256,
        "classes": classes,
    }
    if ref_path is not None:
        ref_vol = np.asarray(nib.load(str(ref_path)).dataobj)
        metrics = evaluate_case_v2(
            mask,
            ref_vol,
            case_id=case_id,
            spacing_mm=nib.affines.voxel_sizes(nii.affine),
        )
        regions = {**metrics["primary_regions"], **metrics["auxiliary_regions"]}
        res["reference_dice"] = {code: row["dice"] for code, row in regions.items()}
        res["macro4_dice"] = metrics["primary_macro_4"]["dice_all"]
        res["reference_regions"] = {
            code: {
                "hd95_mm": row["hd95_mm"],
                "pred_present": row["pred_voxels"] > 0,
                "ref_present": row["ref_voxels"] > 0,
            }
            for code, row in regions.items()
        }
    return res


def test_complete_3model_pdf_with_reference_agreement_gradcam_and_verified_atlas(tmp_path: Path):
    case_id = "SYNTH-COMPLETE-001"
    mri_paths, ref_path = _make_synthetic_case(tmp_path, case_id)
    ref_vol = np.asarray(nib.load(str(ref_path)).dataobj)
    affine = nib.load(str(ref_path)).affine

    # Three distinct predictions so agreement is <100% and each model differs slightly
    preds: dict[str, Path] = {}
    for mid, shift in (("attention_unet", 0), ("nnunet", 1), ("swin_unetr", 2)):
        vol = ref_vol.copy()
        if shift == 1:
            vol[9, 9, 7:10] = 2  # small ET->SNFH shift
        elif shift == 2:
            vol[15:18, 9:13, 8:12] = 0  # missing RC (Prediction empty FN)
        p = tmp_path / f"{mid}_pred.nii.gz"
        nib.save(nib.Nifti1Image(vol, affine), str(p))
        preds[mid] = p

    # Valid Grad-CAM heatmaps for Attention U-Net (ET) and nnU-Net (ET)
    hm_att = np.zeros(ref_vol.shape, dtype=np.float32)
    hm_att[9:15, 9:15, 7:13] = 0.85
    hm_att_path = tmp_path / "att_gradcam_cls3.nii.gz"
    nib.save(nib.Nifti1Image(hm_att, affine), str(hm_att_path))

    hm_nn = np.zeros(ref_vol.shape, dtype=np.float32)
    hm_nn[10:15, 9:14, 7:13] = 0.78
    hm_nn_path = tmp_path / "nn_gradcam_cls3.nii.gz"
    nib.save(nib.Nifti1Image(hm_nn, affine), str(hm_nn_path))

    model_runs = {
        "attention_unet": ModelRunEntry(
            model_id="attention_unet",
            display_name="Attention U-Net M3E",
            checkpoint_label="M3E · epoch 17",
            status="completed",
            job_id="job-att",
            result=_build_result_dict(preds["attention_unet"], ref_path, case_id, DEFAULT_MODEL_SPECS["attention_unet"]["default_sha256"]),
            prediction_path=preds["attention_unet"],
            gradcam_entries=(
                GradCAMReportEntry(
                    model_id="attention_unet",
                    target_class=3,
                    target_class_code="ET",
                    target_class_name="Enhancing Tissue",
                    target_layer="model.1.merge",
                    status="ok",
                    n_support_voxels=216,
                    n_active_windows=2,
                    raw_max=0.41,
                    runtime_seconds=42.5,
                    device="cpu",
                    heatmap_path=hm_att_path,
                ),
            ),
        ),
        "nnunet": ModelRunEntry(
            model_id="nnunet",
            display_name="nnU-Net v2",
            checkpoint_label="Original 50-epoch pilot",
            status="completed",
            job_id="job-nn",
            result=_build_result_dict(preds["nnunet"], ref_path, case_id, DEFAULT_MODEL_SPECS["nnunet"]["default_sha256"]),
            prediction_path=preds["nnunet"],
            gradcam_entries=(
                GradCAMReportEntry(
                    model_id="nnunet",
                    target_class=3,
                    target_class_code="ET",
                    target_class_name="Enhancing Tissue",
                    target_layer="decoder.stages.4",
                    status="ok",
                    n_support_voxels=213,
                    n_active_windows=1,
                    raw_max=0.37,
                    runtime_seconds=63.1,
                    device="cpu",
                    heatmap_path=hm_nn_path,
                ),
            ),
        ),
        "swin_unetr": ModelRunEntry(
            model_id="swin_unetr",
            display_name="SwinUNETR",
            checkpoint_label="Scratch baseline · epoch 28",
            status="completed",
            job_id="job-swin",
            result=_build_result_dict(preds["swin_unetr"], ref_path, case_id, DEFAULT_MODEL_SPECS["swin_unetr"]["default_sha256"]),
            prediction_path=preds["swin_unetr"],
        ),
    }

    verified_atlas = {
        "verified": True,
        "template_edition": "MNI152NLin6Asym 1mm",
        "atlas_name": "Harvard-Oxford Cortical/Subcortical",
        "threshold": "max-prob thr25 (25%)",
        "method": "Lesion/cavity-masked SyN",
        "qc_metrics": {"brain_mask_dice": "0.94", "lr_consistency": "100%", "neg_jacobian_pct": "0.02%"},
        "regions": [
            {"region": "Left Frontal Pole", "hemisphere": "Left", "compartment": "ET", "overlap_summary": "38.2%"},
        ],
    }

    pdf_bytes = build_case_comparison_pdf(
        case_id=case_id,
        run_id="run-complete-001",
        mri_paths=mri_paths,
        model_runs=model_runs,
        reference_supplied=True,
        atlas_context=verified_atlas,
        generated_at="2026-12-25 12:00 UTC",
    )

    assert pdf_bytes.startswith(b"%PDF-")
    n_pages = _count_pdf_pages(pdf_bytes)
    assert 2 <= n_pages <= 5
    # 4 matched segmentation panels (T1c + 3 models) + 2 ok Grad-CAM thumbnails = 6 drawn images
    assert _count_drawn_images(pdf_bytes) == 6

    text = _extract_pdf_text(pdf_bytes)
    for required in (
        "RESEARCH USE ONLY",
        "Complete 3-Model Report (3/3 completed)",
        case_id,
        "run-complete-001",
        "T1n, T1c, T2w, T2-FLAIR",
        "Attention U-Net M3E",
        "nnU-Net v2",
        "SwinUNETR",
        "M3E",
        "Original 50-epoch pilot",
        "Scratch baseline",
        "Matched-Slice Multi-Model Segmentation Previews",
        "Four Mutually Exclusive Colored Compartments",
        "NETC + ET",
        "NETC + SNFH + ET",
        "Resection cavity (RC) is strictly excluded",
        "Comparison with Reference Annotation",
        "Macro-4 All-State Dice",
        "Both empty",
        "1.000",
        "Prediction empty (FN)",
        "Cross-Model Comparison",
        "Agreement != Accuracy",
        "Attention U-Net M3E vs. nnU-Net v2",
        "Attention U-Net M3E vs. SwinUNETR",
        "nnU-Net v2 vs. SwinUNETR",
        "model.1.merge",
        "decoder.stages.4",
        "single unflipped canonical view",
        "withheld for SwinUNETR",
        "MNI152NLin6Asym 1mm",
        "max-prob thr25 (25%)",
        "Left Frontal Pole",
        DEFAULT_MODEL_SPECS["attention_unet"]["default_sha256"][:24],
        DEFAULT_MODEL_SPECS["nnunet"]["default_sha256"][:24],
        DEFAULT_MODEL_SPECS["swin_unetr"]["default_sha256"][:24],
        f"Page 1 of {n_pages}",
        f"Page {n_pages} of {n_pages}",
    ):
        assert required in text, f"Missing expected content {required!r} in complete 3-model PDF"

    # KeepTogether verification: Section 4 heading and Macro-4 summary must share the same page stream
    page_streams = _extract_pdf_stream_chunks(pdf_bytes)
    ref_streams = [s for s in page_streams if "Comparison with Reference Annotation" in s]
    assert len(ref_streams) == 1
    assert "Macro-4 All-State Dice" in ref_streams[0]
    assert "Both-Empty Dice 1.000" in ref_streams[0]


def test_partial_run_pdf_honest_statuses_placeholders_and_zero_reuse(tmp_path: Path):
    case_id = "SYNTH-PARTIAL-002"
    mri_paths, ref_path = _make_synthetic_case(tmp_path, case_id)
    att_pred = tmp_path / "att_pred.nii.gz"
    nib.save(nib.load(str(ref_path)), str(att_pred))

    long_error = "CUDA OOM while allocating <tensor & buffer> exceeding 4096 MiB on worker slot #1; retry on CPU"
    model_runs = {
        "attention_unet": {
            "status": "completed",
            "job_id": "job-a",
            "result": _build_result_dict(att_pred, ref_path, case_id, DEFAULT_MODEL_SPECS["attention_unet"]["default_sha256"]),
            "prediction_path": att_pred,
        },
        "nnunet": {
            "status": "running",
            "job_id": "job-b",
        },
        "swin_unetr": {
            "status": "failed",
            "job_id": "job-c",
            "error": long_error,
        },
    }

    pdf_bytes = build_case_comparison_pdf(
        case_id=case_id,
        run_id="run-partial-002",
        mri_paths=mri_paths,
        model_runs=model_runs,
        reference_supplied=True,
    )

    assert pdf_bytes.startswith(b"%PDF-")
    # Only 2 panels: Native T1c + 1 completed model (never fabricates panels for running/failed models!)
    assert _count_drawn_images(pdf_bytes) == 2

    text = _extract_pdf_text(pdf_bytes)
    assert "Partial Run Report (1/3 completed" in text
    assert "Complete 3-Model Report" not in text
    assert "Running" in text
    assert "Failed:" in text
    assert "CUDA OOM while allocating" in text
    assert "at least 2 completed model predictions" in text
    assert "No experimental Grad-CAM overlays were generated" in text
    assert "not included / not verified" in text


def test_no_reference_suppressed_gradcam_unverified_atlas_and_run_adapter(tmp_path: Path):
    case_id = "SYNTH-NOREF-003"
    mri_paths, ref_path = _make_synthetic_case(tmp_path, case_id)

    # Set up prototype.py-style OUTPUT directory layout
    att_dir = tmp_path / "job_att"
    nn_dir = tmp_path / "job_nn"
    att_dir.mkdir()
    nn_dir.mkdir()
    nib.save(nib.load(str(ref_path)), str(att_dir / "prediction.nii.gz"))
    nib.save(nib.load(str(ref_path)), str(nn_dir / "prediction.nii.gz"))

    # Write an all-zero heatmap file on disk for target_absent and a nonzero decoy for uninformative
    affine = nib.load(str(ref_path)).affine
    shape = nib.load(str(ref_path)).shape
    nib.save(nib.Nifti1Image(np.zeros(shape, dtype=np.float32), affine), str(att_dir / "gradcam_cls1.nii.gz"))
    nib.save(nib.Nifti1Image(np.ones(shape, dtype=np.float32) * 0.9, affine), str(nn_dir / "gradcam_cls4.nii.gz"))

    run_jobs = {
        "job_att": {
            "batch_id": "job_att",
            "case_id": case_id,
            "model": "attention_unet",
            "status": "completed",
            "paths": mri_paths,
            "reference": None,
            "result": _build_result_dict(att_dir / "prediction.nii.gz", None, case_id, DEFAULT_MODEL_SPECS["attention_unet"]["default_sha256"]),
            "gradcam": {
                1: {
                    "state": "completed",
                    "target_class": 1,
                    "result": {
                        "model": "attention_unet",
                        "target_layer": "model.1.merge",
                        "target_class": 1,
                        "target_class_code": "NETC",
                        "target_class_name": "Non-Enhancing Tumor Core",
                        "status": "target_absent",
                        "status_reason": "0 predicted NETC voxels; overlay suppressed.",
                        "n_support_voxels": 0,
                        "n_active_windows": 0,
                        "raw_max": 0.0,
                        "runtime_seconds": 0.02,
                    },
                },
                3: {
                    # In-progress entry must NOT appear as completed or trigger work
                    "state": "running",
                    "target_class": 3,
                },
            },
        },
        "job_nn": {
            "batch_id": "job_att",
            "case_id": case_id,
            "model": "nnunet",
            "status": "completed",
            "paths": mri_paths,
            "reference": None,
            "result": _build_result_dict(nn_dir / "prediction.nii.gz", None, case_id, DEFAULT_MODEL_SPECS["nnunet"]["default_sha256"]),
            "gradcam": {
                4: {
                    "state": "completed",
                    "target_class": 4,
                    "result": {
                        "model": "nnunet",
                        "target_layer": "decoder.stages.4",
                        "target_class": 4,
                        "target_class_code": "RC",
                        "target_class_name": "Resection Cavity",
                        "status": "uninformative",
                        "status_reason": "Degenerate positive gradients; suppressed.",
                        "n_support_voxels": 48,
                        "n_active_windows": 1,
                        "raw_max": 0.0,
                        "runtime_seconds": 12.0,
                    },
                },
            },
        },
    }

    unverified_atlas = {
        "verified": False,
        "reason": "Failed healthy-brain Dice QC threshold",
        "template_edition": "SHOULD_NOT_APPEAR_EDITION",
        "regions": [{"region": "SHOULD_NOT_APPEAR_REGION", "hemisphere": "Left", "compartment": "ET", "overlap_summary": "99%"}],
    }

    pdf_bytes = build_case_comparison_pdf_from_run(
        run_id="job_att",
        run_jobs=run_jobs,
        output_dir=tmp_path,
        atlas_context=unverified_atlas,
        model_availability={"attention_unet": True, "nnunet": True, "swin_unetr": False},
    )

    assert pdf_bytes.startswith(b"%PDF-")
    # 3 images ONLY (T1c + 2 completed models). Zero thumbnails for suppressed Grad-CAM entries!
    assert _count_drawn_images(pdf_bytes) == 3

    text = _extract_pdf_text(pdf_bytes)
    assert "Partial Run Report (2/3 completed" in text
    assert "Unavailable" in text
    assert "No reference annotation" in text
    assert "target_absent" in text
    assert "uninformative" in text
    assert "Failed healthy-brain Dice QC threshold" in text
    # Unverified atlas details must NEVER leak into the PDF
    assert "SHOULD_NOT_APPEAR_EDITION" not in text
    assert "SHOULD_NOT_APPEAR_REGION" not in text


def test_zero_completed_models_and_swin_gradcam_strictly_withheld(tmp_path: Path):
    """Verify 0/3 partial report renders cleanly and SwinUNETR Grad-CAM entries are never emitted."""
    case_id = "SYNTH-ZERO-004"
    mri_paths, ref_path = _make_synthetic_case(tmp_path, case_id)
    hm_swin = tmp_path / "swin_decoy.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((24, 24, 20), dtype=np.float32) * 0.9, np.eye(4)), str(hm_swin))

    # Case A: 0 completed models (queued + not_run + unavailable)
    pdf_zero = build_case_comparison_pdf(
        case_id=case_id,
        run_id="run-zero-004",
        mri_paths=mri_paths,
        model_runs={
            "attention_unet": {"status": "queued", "job_id": "j1"},
            "nnunet": {"status": "unavailable"},
        },
        reference_supplied=False,
    )
    assert pdf_zero.startswith(b"%PDF-")
    assert _count_drawn_images(pdf_zero) == 1  # Native T1c midpoint panel only
    txt_zero = _extract_pdf_text(pdf_zero)
    assert "Partial Run Report (0/3 completed" in txt_zero
    assert "Queued" in txt_zero
    assert "Unavailable" in txt_zero
    assert "Not run" in txt_zero
    assert "0 of 3 completed" in txt_zero

    # Case B: Completed SwinUNETR with a mistakenly attached Grad-CAM entry -> strictly ignored
    swin_pred = tmp_path / "swin_pred.nii.gz"
    nib.save(nib.load(str(ref_path)), str(swin_pred))
    pdf_swin = build_case_comparison_pdf(
        case_id=case_id,
        run_id="run-swin-gc-004",
        mri_paths=mri_paths,
        model_runs={
            "swin_unetr": {
                "status": "completed",
                "job_id": "j-swin",
                "result": _build_result_dict(
                    swin_pred, None, case_id, DEFAULT_MODEL_SPECS["swin_unetr"]["default_sha256"]
                ),
                "prediction_path": swin_pred,
                "gradcam": {
                    3: {
                        "state": "completed",
                        "target_class": 3,
                        "result": {
                            "model": "swin_unetr",
                            "target_layer": "FORBIDDEN_SWIN_LAYER",
                            "target_class": 3,
                            "status": "ok",
                            "heatmap_path": str(hm_swin),
                        },
                    }
                },
            }
        },
        reference_supplied=False,
    )
    assert pdf_swin.startswith(b"%PDF-")
    assert _count_drawn_images(pdf_swin) == 2  # T1c + SwinUNETR segmentation ONLY; zero Grad-CAM thumbnails
    txt_swin = _extract_pdf_text(pdf_swin)
    assert "FORBIDDEN_SWIN_LAYER" not in txt_swin
    assert "No experimental Grad-CAM overlays were generated" in txt_swin


def _real_fold0_assets_present() -> bool:
    required = [
        REAL_RAW_DIR / f"{REAL_CASE_ID}-t1n.nii",
        REAL_RAW_DIR / f"{REAL_CASE_ID}-t1c.nii",
        REAL_RAW_DIR / f"{REAL_CASE_ID}-t2w.nii",
        REAL_RAW_DIR / f"{REAL_CASE_ID}-t2f.nii",
        REAL_RAW_DIR / f"{REAL_CASE_ID}-seg.nii",
        *REAL_PRED_PATHS.values(),
    ]
    return all(p.is_file() for p in required)


@pytest.mark.skipif(not _real_fold0_assets_present(), reason="Local Fold 0 inner-val assets not configured")
def test_generate_real_fold0_qa_sample_pdfs():
    """Generate and verify full 3-model and partial-run QA sample PDFs from real Fold 0 inner-val predictions."""
    QA_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    mri_paths = {
        mod: REAL_RAW_DIR / f"{REAL_CASE_ID}-{mod}.nii"
        for mod in ("t1n", "t1c", "t2w", "t2f")
    }
    ref_path = REAL_RAW_DIR / f"{REAL_CASE_ID}-seg.nii"

    # Build real Grad-CAM entries from existing saved feasibility heatmaps (strictly read-only)
    m3e_gc_entries: list[GradCAMReportEntry] = []
    nn_gc_entries: list[GradCAMReportEntry] = []
    for cls_val, code in ((3, "ET"), (4, "RC")):
        hm_m3e = REAL_GRADCAM_M3E_DIR / f"{REAL_CASE_ID}_cls{cls_val}_{code}_gradcam_native.nii.gz"
        if hm_m3e.is_file():
            pred_vol = np.asarray(nib.load(str(REAL_PRED_PATHS["attention_unet"])).dataobj)
            n_sup = int(np.count_nonzero(pred_vol == cls_val))
            hm_max = float(np.asarray(nib.load(str(hm_m3e)).dataobj).max())
            m3e_gc_entries.append(
                GradCAMReportEntry(
                    model_id="attention_unet",
                    target_class=cls_val,
                    target_class_code=code,
                    target_class_name=LABEL_DEFINITIONS_V2[cls_val].name,
                    target_layer="model.1.merge",
                    status="ok" if (n_sup > 0 and hm_max > 0) else "target_absent",
                    status_reason="" if n_sup > 0 else f"0 predicted {code} voxels.",
                    n_support_voxels=n_sup,
                    n_active_windows=4 if n_sup > 0 else 0,
                    raw_max=hm_max,
                    runtime_seconds=51.4,
                    device="cpu",
                    heatmap_path=hm_m3e,
                )
            )
        hm_nn = REAL_GRADCAM_NNUNET_DIR / f"{REAL_CASE_ID}_cls{cls_val}_{code}_gradcam_native.nii.gz"
        if hm_nn.is_file():
            pred_vol = np.asarray(nib.load(str(REAL_PRED_PATHS["nnunet"])).dataobj)
            n_sup = int(np.count_nonzero(pred_vol == cls_val))
            hm_max = float(np.asarray(nib.load(str(hm_nn)).dataobj).max())
            nn_gc_entries.append(
                GradCAMReportEntry(
                    model_id="nnunet",
                    target_class=cls_val,
                    target_class_code=code,
                    target_class_name=LABEL_DEFINITIONS_V2[cls_val].name,
                    target_layer="decoder.stages.4",
                    status="ok" if (n_sup > 0 and hm_max > 0) else "target_absent",
                    status_reason="" if n_sup > 0 else f"0 predicted {code} voxels.",
                    n_support_voxels=n_sup,
                    n_active_windows=2 if n_sup > 0 else 0,
                    raw_max=hm_max,
                    runtime_seconds=68.2,
                    device="cpu",
                    heatmap_path=hm_nn,
                )
            )

    full_runs = {
        "attention_unet": ModelRunEntry(
            model_id="attention_unet",
            display_name="Attention U-Net M3E",
            checkpoint_label="M3E · epoch 17",
            status="completed",
            job_id="qa-att-02194",
            result=_build_result_dict(
                REAL_PRED_PATHS["attention_unet"], ref_path, REAL_CASE_ID,
                DEFAULT_MODEL_SPECS["attention_unet"]["default_sha256"],
            ),
            prediction_path=REAL_PRED_PATHS["attention_unet"],
            gradcam_entries=tuple(m3e_gc_entries),
        ),
        "nnunet": ModelRunEntry(
            model_id="nnunet",
            display_name="nnU-Net v2",
            checkpoint_label="Original 50-epoch pilot",
            status="completed",
            job_id="qa-nn-02194",
            result=_build_result_dict(
                REAL_PRED_PATHS["nnunet"], ref_path, REAL_CASE_ID,
                DEFAULT_MODEL_SPECS["nnunet"]["default_sha256"],
            ),
            prediction_path=REAL_PRED_PATHS["nnunet"],
            gradcam_entries=tuple(nn_gc_entries),
        ),
        "swin_unetr": ModelRunEntry(
            model_id="swin_unetr",
            display_name="SwinUNETR",
            checkpoint_label="Scratch baseline · epoch 28",
            status="completed",
            job_id="qa-swin-02194",
            result=_build_result_dict(
                REAL_PRED_PATHS["swin_unetr"], ref_path, REAL_CASE_ID,
                DEFAULT_MODEL_SPECS["swin_unetr"]["default_sha256"],
            ),
            prediction_path=REAL_PRED_PATHS["swin_unetr"],
        ),
    }

    full_pdf = build_case_comparison_pdf(
        case_id=REAL_CASE_ID,
        run_id="qa-fold0-3model-02194",
        mri_paths=mri_paths,
        model_runs=full_runs,
        reference_supplied=True,
        atlas_context=None,
    )
    full_out = QA_OUTPUT_DIR / "sample_3model_report.pdf"
    full_out.write_bytes(full_pdf)

    assert full_pdf.startswith(b"%PDF-")
    assert _count_pdf_pages(full_pdf) >= 2
    full_text = _extract_pdf_text(full_pdf)
    assert "Complete 3-Model Report (3/3 completed)" in full_text
    assert REAL_CASE_ID in full_text
    assert "Macro-4 All-State Dice" in full_text
    assert "model.1.merge" in full_text
    assert "decoder.stages.4" in full_text

    # Partial-run sample PDF (1 completed, 1 running, 1 failed)
    partial_runs = {
        "attention_unet": full_runs["attention_unet"],
        "nnunet": ModelRunEntry(
            model_id="nnunet",
            display_name="nnU-Net v2",
            checkpoint_label="Original 50-epoch pilot",
            status="running",
            job_id="qa-nn-partial",
        ),
        "swin_unetr": ModelRunEntry(
            model_id="swin_unetr",
            display_name="SwinUNETR",
            checkpoint_label="Scratch baseline · epoch 28",
            status="failed",
            job_id="qa-swin-partial",
            error="Inference exceeded local worker timeout on CPU; rerun individually to complete.",
        ),
    }
    partial_pdf = build_case_comparison_pdf(
        case_id=REAL_CASE_ID,
        run_id="qa-fold0-partial-02194",
        mri_paths=mri_paths,
        model_runs=partial_runs,
        reference_supplied=True,
        atlas_context={"verified": False, "reason": "Pending F2 registration verification"},
    )
    partial_out = QA_OUTPUT_DIR / "sample_partial_report.pdf"
    partial_out.write_bytes(partial_pdf)

    assert partial_pdf.startswith(b"%PDF-")
    assert _count_pdf_pages(partial_pdf) >= 2
    partial_text = _extract_pdf_text(partial_pdf)
    assert "Partial Run Report (1/3 completed" in partial_text
    assert "at least 2 completed model predictions" in partial_text
    assert "Pending F2 registration verification" in partial_text
