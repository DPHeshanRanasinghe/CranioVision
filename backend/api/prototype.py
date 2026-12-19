"""Local research prototype API for the corrected five-label models."""
from __future__ import annotations

import io
import json
import logging
import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from uuid import uuid4

import nibabel as nib
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from PIL import Image, ImageColor

from services.corrected_inference import MODELS, model_files, predict
from src.cranovision.data.preprocessing_v2 import (
    MODALITY_ORDER_V2, load_verified_manifest_v2, resolve_case_paths_v2,
)

router = APIRouter()
log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
GUIDE = json.loads((ROOT / "data/measurement_guide.json").read_text(encoding="utf-8"))
DATA = Path(os.getenv("CRANIOVISION_DATA_DIR", str(ROOT / "data/raw/BraTS2024_small_dataset")))
OUTPUT = Path(os.getenv("CRANIOVISION_JOB_DIR", str(ROOT / "outputs/prototype_jobs")))
FOLD = load_verified_manifest_v2()["folds"][0]
LOCKED_GROUPS = {case.rsplit("-", 1)[0].casefold() for case in FOLD["test_cases"]}
UPLOAD_NAME = re.compile(r"([a-zA-Z0-9][a-zA-Z0-9_-]{0,127})-(t1n|t1c|t2w|t2f|seg)(\.nii(?:\.gz)?)", re.I)
UPLOAD_LIMIT = 128 * 1024**2
worker = ThreadPoolExecutor(max_workers=1)
lock = Lock()
jobs: dict[str, dict] = {}


def available(model_id: str) -> bool:
    files = model_files(model_id)
    return bool(files) and all(path.is_file() for path in files)


@router.get("/models")
def models():
    return [
        {"id": key, "name": name, "checkpoint": checkpoint, "available": available(key)}
        for key, (name, checkpoint, _, _) in MODELS.items()
    ]


@router.get("/measurement-guide")
def measurement_guide():
    return GUIDE


def demo_paths(case_id: str) -> dict[str, Path]:
    if case_id not in FOLD["val_cases"]:
        raise HTTPException(404, "Only Fold 0 inner-validation demos are available.")
    try:
        paths = resolve_case_paths_v2(DATA / case_id, case_id, require_label=False)
    except FileNotFoundError as exc:
        raise HTTPException(404, "Demo MRI files are unavailable.") from exc
    return {modality: paths[modality] for modality in MODALITY_ORDER_V2}


@router.get("/demo-cases")
def demo_cases():
    cases = []
    for case in FOLD["val_cases"]:
        try:
            demo_paths(case)
        except HTTPException:
            continue
        cases.append(case)
    return cases


def check_model(model: str) -> None:
    if model not in MODELS:
        raise HTTPException(422, "Choose one of the three corrected models.")
    if not available(model):
        raise HTTPException(503, "The selected checkpoint is unavailable.")


def reference_measurements(target: Path, reference: Path, case_id: str) -> dict:
    from src.cranovision.training.metrics_v2 import evaluate_case_v2

    pred, ref = nib.load(target), nib.load(reference)
    if pred.shape != ref.shape or not np.allclose(pred.affine, ref.affine, atol=1e-5, rtol=0):
        raise ValueError("Reference mask geometry differs from the MRI.")
    metrics = evaluate_case_v2(
        np.asarray(pred.dataobj), np.asarray(ref.dataobj), case_id=case_id,
        spacing_mm=nib.affines.voxel_sizes(pred.affine),
    )
    regions = {**metrics["primary_regions"], **metrics["auxiliary_regions"]}
    return {
        "reference_dice": {code: row["dice"] for code, row in regions.items()},
        "macro4_dice": metrics["primary_macro_4"]["dice_all"],
        "reference_regions": {
            code: {
                "hd95_mm": row["hd95_mm"],
                "pred_present": row["pred_voxels"] > 0,
                "ref_present": row["ref_voxels"] > 0,
            }
            for code, row in regions.items()
        },
    }


def execute(job_id: str, model: str, case_id: str, paths: dict[str, Path], reference: Path | None) -> None:
    with lock:
        jobs[job_id]["status"] = "running"
    target = OUTPUT / job_id / "prediction.nii.gz"
    try:
        result = predict(model, paths, case_id, target)
    except Exception as exc:
        log.exception("Inference failed for job %s", job_id)
        message = str(exc) if isinstance(exc, ValueError) else "Inference failed. Check the local server log."
        with lock:
            jobs[job_id].update(status="failed", error=message)
    else:
        if reference is not None:
            try:
                result.update(reference_measurements(target, reference, case_id))
            except Exception:
                log.exception("Reference scoring failed for job %s", job_id)
                result["reference_error"] = "The reference mask could not be scored. Check its geometry and labels."
        with lock:
            jobs[job_id].update(status="completed", result=result)


def selected_models(model: str, additional_models: list[str]) -> list[str]:
    selected = list(dict.fromkeys([model, *additional_models]))
    for candidate in selected:
        check_model(candidate)
    return selected


def submit(job_id: str, models: list[str], case_id: str, paths: dict[str, Path], reference: Path | None):
    batch = []
    for index, model in enumerate(models):
        identifier = job_id if index == 0 else uuid4().hex
        (OUTPUT / identifier).mkdir(parents=True, exist_ok=True)
        with lock:
            jobs[identifier] = {
                "status": "queued", "model": model, "case_id": case_id, "paths": paths,
                "batch_id": job_id, "reference": reference,
            }
        batch.append({"id": identifier, "model": model})
        worker.submit(execute, identifier, model, case_id, paths, reference)
    return {"id": job_id, "jobs": batch}


@router.post("/demo-cases/{case_id}", status_code=202)
def run_demo(case_id: str, model: str = Form(...), additional_models: list[str] = Form(default=[])):
    selected = selected_models(model, additional_models)
    paths = demo_paths(case_id)
    reference = resolve_case_paths_v2(DATA / case_id, case_id, require_label=False)["seg"]
    return submit(uuid4().hex, selected, case_id, paths, reference)


@router.post("/upload", status_code=202)
def upload(model: str = Form(...), files: list[UploadFile] = File(...), additional_models: list[str] = Form(default=[])):
    selected = selected_models(model, additional_models)
    if len(files) not in (4, 5):
        raise HTTPException(422, "Upload four MRI modalities and optionally one reference mask.")
    matches = [UPLOAD_NAME.fullmatch(item.filename or "") for item in files]
    if any(match is None for match in matches):
        raise HTTPException(422, "Use case-t1n, case-t1c, case-t2w, case-t2f and optionally case-seg NIfTI filenames.")
    case_ids = {match[1].casefold() for match in matches}
    modalities = {match[2].lower() for match in matches}
    if len(case_ids) != 1 or len(modalities) != len(files) or not set(MODALITY_ORDER_V2).issubset(modalities):
        raise HTTPException(422, "The four distinct modalities must share a case ID.")
    case_id = matches[0][1]
    if case_id.casefold() in LOCKED_GROUPS or case_id.rsplit("-", 1)[0].casefold() in LOCKED_GROUPS:
        raise HTTPException(403, "This case belongs to a locked Fold 0 outer-test group.")
    if any(item.size is not None and not 0 < item.size <= UPLOAD_LIMIT for item in files):
        raise HTTPException(413, "Each modality must be between 1 byte and 128 MiB.")
    job_id = uuid4().hex
    folder = OUTPUT / job_id
    folder.mkdir(parents=True)
    paths = {}
    try:
        for item, match in zip(files, matches):
            modality = match[2].lower()
            path = folder / f"{case_id}-{modality}{match[3].lower()}"
            with path.open("wb") as stream:
                size = 0
                for block in iter(lambda: item.file.read(1024**2), b""):
                    size += len(block)
                    if size > UPLOAD_LIMIT:
                        raise HTTPException(413, "Each modality must be at most 128 MiB.")
                    stream.write(block)
                if size == 0:
                    raise HTTPException(422, "MRI files must be nonempty.")
            paths[modality] = path
    except Exception:
        shutil.rmtree(folder)
        raise
    finally:
        for item in files:
            item.file.close()
    reference = paths.pop("seg", None)
    return submit(job_id, selected, case_id, paths, reference)


def get_job(job_id: str, *, completed: bool = False) -> dict:
    with lock:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "Unknown job.")
        if completed and job["status"] != "completed":
            raise HTTPException(409, "This prediction is unavailable.")
        return job.copy()


@router.get("/jobs/{job_id}")
def job_status(job_id: str):
    job = get_job(job_id)
    return {key: value for key, value in job.items() if key not in {"paths", "reference"}}


@router.get("/runs/{run_id}")
def run_status(run_id: str):
    with lock:
        initial = jobs.get(run_id)
        if initial is None or initial["batch_id"] != run_id:
            raise HTTPException(404, "This run is unavailable. Start a new case if the local server restarted.")
        return {
            "id": run_id,
            "jobs": [
                {"id": key, "model": job["model"]}
                for key, job in jobs.items() if job["batch_id"] == run_id
            ],
        }


@router.post("/runs/{run_id}/models/{model}", status_code=202)
def add_model(run_id: str, model: str):
    check_model(model)
    with lock:
        initial = jobs.get(run_id)
        if initial is None or initial["batch_id"] != run_id:
            raise HTTPException(404, "This run is unavailable. Start a new case if the local server restarted.")
        existing = next(
            ((key, job) for key, job in jobs.items() if job["batch_id"] == run_id and job["model"] == model),
            None,
        )
        if existing and existing[1]["status"] != "failed":
            return {"id": existing[0], "model": model}
        identifier = existing[0] if existing else uuid4().hex
        (OUTPUT / identifier).mkdir(parents=True, exist_ok=True)
        case_id, paths, reference = initial["case_id"], initial["paths"], initial.get("reference")
        jobs[identifier] = {
            "status": "queued", "model": model, "case_id": case_id, "paths": paths,
            "batch_id": run_id, "reference": reference,
        }
    worker.submit(execute, identifier, model, case_id, paths, reference)
    return {"id": identifier, "model": model}


@router.get("/jobs/{job_id}/prediction")
def download(job_id: str):
    job = get_job(job_id, completed=True)
    return FileResponse(OUTPUT / job_id / "prediction.nii.gz", filename=f"{job['case_id']}-{job['model']}-seg.nii.gz")


def _build_axial_preview_png(t1c_path: Path, mask_path: Path, classes: list[dict]) -> tuple[bytes, int, int]:
    """Render a crisp side-by-side T1c & segmentation overlay axial preview (PNG bytes, 1-based slice, total slices)."""
    t1c_nii = nib.load(t1c_path)
    mask_nii = nib.load(mask_path)
    mask_vol = np.asarray(mask_nii.dataobj)
    n_slices = int(mask_vol.shape[2])
    fg_per_slice = np.count_nonzero(mask_vol > 0, axis=(0, 1))
    z_idx = int(np.argmax(fg_per_slice)) if int(fg_per_slice.max()) > 0 else (n_slices // 2)

    plane = np.rot90(np.asarray(t1c_nii.dataobj[:, :, z_idx], dtype=np.float32))
    fg_vals = plane[plane != 0]
    low, high = np.percentile(fg_vals, (1, 99)) if fg_vals.size else (0.0, 1.0)
    gray = np.clip((plane - low) / max(high - low, 1e-6), 0, 1) * 255.0
    gray[plane == 0] = 0.0
    base_rgb = np.repeat(gray[..., None], 3, axis=2)

    overlay_rgb = base_rgb.copy()
    labels_2d = np.rot90(mask_vol[:, :, z_idx])
    alpha = 0.62
    for entry in classes:
        region = labels_2d == entry["value"]
        if region.any():
            rgb = np.asarray(ImageColor.getrgb(entry["color"]), dtype=np.float32)
            overlay_rgb[region] = overlay_rgb[region] * (1.0 - alpha) + rgb * alpha

    # Preserve physical in-plane aspect ratio and compose clean side-by-side canvas
    spacing = nib.affines.voxel_sizes(t1c_nii.affine)[:2]
    panel_h = 230
    scale_x = float(spacing[0] / max(float(spacing.min()), 1e-6))
    scale_y = float(spacing[1] / max(float(spacing.min()), 1e-6))
    raw_h, raw_w = base_rgb.shape[:2]
    aspect = (raw_w * scale_x) / max(raw_h * scale_y, 1e-6)
    panel_w = max(80, min(260, int(round(panel_h * aspect))))

    left_img = Image.fromarray(base_rgb.astype(np.uint8)).resize((panel_w, panel_h), Image.Resampling.BILINEAR)
    right_img = Image.fromarray(overlay_rgb.astype(np.uint8)).resize((panel_w, panel_h), Image.Resampling.NEAREST)

    pad = 12
    canvas = Image.new("RGB", (panel_w * 2 + pad * 3, panel_h + pad * 2), color=(13, 20, 32))
    canvas.paste(left_img, (pad, pad))
    canvas.paste(right_img, (panel_w + pad * 2, pad))

    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue(), z_idx + 1, n_slices


@router.get("/jobs/{job_id}/report")
def report(job_id: str, inline: bool = False):
    from xml.sax.saxutils import escape

    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Image as RLImage, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    job = get_job(job_id, completed=True)
    result = job["result"]
    name, checkpoint, _, _ = MODELS[job["model"]]
    mri = nib.load(job["paths"]["t1n"])
    spacing = " × ".join(f"{value:.2f}" for value in nib.affines.voxel_sizes(mri.affine))
    orientation = "".join(result.get("orientation", [])) or "Native"

    buffer = io.BytesIO()
    page_w, _ = A4
    margin = 16 * mm
    usable_w = page_w - 2 * margin
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=margin,
        rightMargin=margin,
        topMargin=16 * mm,
        bottomMargin=18 * mm,
        title=f"CranioVision Research Report — {job['case_id']} ({name})",
    )

    base_styles = getSampleStyleSheet()
    navy = colors.HexColor("#0B2545")
    slate_900 = colors.HexColor("#111827")
    slate_600 = colors.HexColor("#4B5563")
    slate_200 = colors.HexColor("#E5E7EB")
    ice_bg = colors.HexColor("#F1F5F9")
    brand_bg = colors.HexColor("#EFF6FF")
    amber_bg = colors.HexColor("#FFFBEB")
    amber_border = colors.HexColor("#F59E0B")
    sky_bg = colors.HexColor("#F0F9FF")
    sky_border = colors.HexColor("#7DD3FC")

    s_title = ParagraphStyle("CVTitle", parent=base_styles["Title"], fontName="Helvetica-Bold", fontSize=18, leading=22, textColor=colors.white, alignment=0, spaceAfter=2)
    s_subtitle = ParagraphStyle("CVSub", parent=base_styles["BodyText"], fontName="Helvetica", fontSize=9.5, leading=13, textColor=colors.HexColor("#DBEAFE"), spaceAfter=0)
    s_h2 = ParagraphStyle("CVH2", parent=base_styles["Heading2"], fontName="Helvetica-Bold", fontSize=11.5, leading=15, textColor=navy, spaceBefore=10, spaceAfter=4)
    s_h3 = ParagraphStyle("CVH3", parent=base_styles["Heading3"], fontName="Helvetica-Bold", fontSize=9.5, leading=13, textColor=slate_900, spaceBefore=6, spaceAfter=3)
    s_body = ParagraphStyle("CVBody", parent=base_styles["BodyText"], fontName="Helvetica", fontSize=8.8, leading=12.5, textColor=slate_900, spaceAfter=4)
    s_small = ParagraphStyle("CVSmall", parent=base_styles["BodyText"], fontName="Helvetica", fontSize=8.0, leading=11.2, textColor=slate_600, spaceAfter=3)
    s_cell = ParagraphStyle("CVCell", parent=base_styles["BodyText"], fontName="Helvetica", fontSize=8.3, leading=11.2, textColor=slate_900, spaceAfter=0)
    s_cell_bold = ParagraphStyle("CVCellBold", parent=s_cell, fontName="Helvetica-Bold")
    s_mono = ParagraphStyle("CVMono", parent=s_cell, fontName="Courier", fontSize=8.2)
    s_warn = ParagraphStyle("CVWarn", parent=s_small, fontName="Helvetica-Bold", textColor=colors.HexColor("#92400E"), spaceAfter=0)

    def p(text: str, style=s_body) -> Paragraph:
        return Paragraph(escape(text), style)

    def styled_table(headers, rows, widths, right_cols=()):
        grid = Table([headers, *rows], colWidths=widths, repeatRows=1, hAlign="LEFT")
        cmds = [
            ("BACKGROUND", (0, 0), (-1, 0), navy),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 8.4),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ("LINEBELOW", (0, 0), (-1, -1), 0.4, slate_200),
            ("BOX", (0, 0), (-1, -1), 0.5, slate_200),
        ]
        for col in right_cols:
            cmds.append(("ALIGN", (col, 0), (col, -1), "RIGHT"))
        grid.setStyle(TableStyle(cmds))
        return grid

    story = []

    # 1. Navy Header Banner
    banner = Table(
        [[
            Paragraph("<b>CranioVision</b>", s_title),
            Paragraph("Post-Treatment Glioma MRI · Research Segmentation Report", s_subtitle),
        ]],
        colWidths=[usable_w * 0.34, usable_w * 0.66],
    )
    banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), navy),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ("LEFTPADDING", (0, 0), (-1, -1), 12),
        ("RIGHTPADDING", (0, 0), (-1, -1), 12),
    ]))
    story.append(banner)

    scope_bar = Table(
        [[Paragraph("RESEARCH USE ONLY — Automated Fold 0 development segmentation. Not cleared for clinical diagnosis or surgical planning.", s_warn)]],
        colWidths=[usable_w],
    )
    scope_bar.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), amber_bg),
        ("BOX", (0, 0), (-1, -1), 0.75, amber_border),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.extend([Spacer(1, 5), scope_bar, Spacer(1, 8)])

    # 2. Scan & Model Metadata Summary Card
    ref_status = "Supplied (single-scan scores in Section 2)" if "reference_dice" in result else "Not supplied"
    meta_rows = [
        [p("Case ID", s_cell_bold), p(job["case_id"], s_mono), p("Selected Model", s_cell_bold), p(f"{name} ({checkpoint})", s_cell)],
        [p("Native Grid", s_cell_bold), p(f"{' × '.join(map(str, result['shape']))} voxels ({orientation})", s_mono), p("Compute Device", s_cell_bold), p(result["device"].upper(), s_mono)],
        [p("Voxel Spacing", s_cell_bold), p(f"{spacing} mm", s_mono), p("Reference Annotation", s_cell_bold), p(ref_status, s_cell)],
    ]
    meta_tbl = Table(meta_rows, colWidths=[usable_w * 0.16, usable_w * 0.34, usable_w * 0.19, usable_w * 0.31])
    meta_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), ice_bg),
        ("BOX", (0, 0), (-1, -1), 0.5, slate_200),
        ("INNERGRID", (0, 0), (-1, -1), 0.35, slate_200),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(meta_tbl)

    # 3. Embedded Axial T1c vs. Segmentation Preview Strip
    try:
        png_bytes, z_one, z_total = _build_axial_preview_png(
            job["paths"]["t1c"], OUTPUT / job_id / "prediction.nii.gz", result["classes"],
        )
        preview_im = RLImage(io.BytesIO(png_bytes))
        max_w = usable_w
        max_h = 56 * mm
        ratio = min(max_w / max(preview_im.imageWidth, 1), max_h / max(preview_im.imageHeight, 1))
        preview_im.drawWidth = preview_im.imageWidth * ratio
        preview_im.drawHeight = preview_im.imageHeight * ratio
        preview_im.hAlign = "CENTER"
        story.extend([
            Spacer(1, 7),
            preview_im,
            p(
                f"Native T1c MRI (left) and {name} 5-label overlay (right) — axial slice {z_one} of {z_total} "
                "(automatically centered on peak predicted foreground; native MRI space).",
                s_small,
            ),
        ])
    except Exception:
        log.debug("Skipping embedded PDF preview for job %s", job_id, exc_info=True)

    # 4. Section 1: Predicted Volume Breakdown (4 Colored Compartments distinct from 2 Combined Regions)
    volumes = {item["code"]: item["volume_ml"] for item in result["classes"]}
    volumes["TC"] = volumes.get("ET", 0.0) + volumes.get("NETC", 0.0)
    volumes["WT"] = volumes["TC"] + volumes.get("SNFH", 0.0)

    story.append(p("1. Predicted Volume Breakdown (mL)", s_h2))
    story.append(p("All volumes are reported in millilitres (1 mL = 1 cm³) on the scan's native voxel grid. Four mutually exclusive colored compartments are separated from the two derived combined tumor regions.", s_small))

    story.append(p("A. Four Colored Compartments (Mutually Exclusive — Shown in Viewer)", s_h3))
    comp_order = ["ET", "NETC", "SNFH", "RC"]
    ordered_classes = [
        next((item for item in result["classes"] if item["code"] == code), None)
        for code in comp_order
    ]
    display_classes = [item for item in ordered_classes if item is not None] or list(result["classes"])
    comp_rows = []
    comp_style_extra = []
    for row_idx, item in enumerate(display_classes, start=1):
        code = item["code"]
        term, meaning = GUIDE["regions"].get(code, (item["name"], ""))
        comp_rows.append([
            "",
            p(f"{term} ({code})", s_cell_bold),
            p(meaning, s_cell),
            p(f"{item['volume_ml']:.2f} mL", s_mono),
        ])
        comp_style_extra.append(("BACKGROUND", (0, row_idx), (0, row_idx), colors.HexColor(item["color"])))

    comp_tbl = styled_table(
        ["Color", "Compartment", "Plain-language meaning", "Volume (mL)"],
        comp_rows,
        [usable_w * 0.07, usable_w * 0.27, usable_w * 0.50, usable_w * 0.16],
        right_cols=(3,),
    )
    if comp_style_extra:
        comp_tbl.setStyle(TableStyle(comp_style_extra))
    story.append(comp_tbl)

    story.append(p("B. Combined Tumor Regions (Derived Sums — Exclude Resection Cavity; Do Not Add Again)", s_h3))
    combo_defs = [
        ("TC", "NETC + ET", volumes["TC"]),
        ("WT", "NETC + SNFH + ET", volumes["WT"]),
    ]
    combo_rows = []
    for code, formula, val in combo_defs:
        term, meaning = GUIDE["regions"].get(code, (code, ""))
        combo_rows.append([
            p(f"{term} ({code})", s_cell_bold),
            p(formula, s_mono),
            p(meaning, s_cell),
            p(f"{val:.2f} mL", s_mono),
        ])
    story.append(styled_table(
        ["Combined Region", "Formula", "Plain-language meaning", "Volume (mL)"],
        combo_rows,
        [usable_w * 0.24, usable_w * 0.17, usable_w * 0.43, usable_w * 0.16],
        right_cols=(3,),
    ))

    # 5. Section 2: Reference Annotation Comparison (explicitly labeled as requiring reference mask)
    reference_start = len(story)
    story.append(p("2. Comparison with Reference Annotation (Requires Reference Mask)", s_h2))
    if "reference_dice" in result:
        story.append(p(
            f"Macro-4 All-State Dice (this scan): {result['macro4_dice']:.3f} — equal average of ET, TC, WT, and RC Dice against the supplied reference annotation. Single-scan scores do not represent expected accuracy on unseen patients.",
            s_body,
        ))
        region_groups = [("ET", "Macro-4"), ("TC", "Macro-4 (NETC+ET)"), ("WT", "Macro-4 (NETC+SNFH+ET)"),
                         ("RC", "Macro-4"), ("NETC", "Component"), ("SNFH", "Component")]
        ref_rows = []
        for code, group_label in region_groups:
            if code not in result["reference_dice"]:
                continue
            score = result["reference_dice"][code]
            detail = result.get("reference_regions", {}).get(code, {})
            distance = detail.get("hd95_mm")
            state = "—"
            if detail:
                state = {
                    (True, True): "Both present",
                    (False, False): "Both empty",
                    (False, True): "Prediction empty (FN)",
                    (True, False): "Reference empty (FP)",
                }[detail["pred_present"], detail["ref_present"]]
            term = GUIDE["regions"].get(code, (code, ""))[0]
            ref_rows.append([
                p(f"{term} ({code})", s_cell_bold),
                p(group_label, s_small),
                p(f"{score:.3f}", s_mono),
                p(f"{distance:.2f} mm" if distance is not None else "—", s_mono),
                p(state, s_cell),
            ])
        story.append(styled_table(
            ["Region", "Group", "Dice", "HD95 (mm)", "Region status"],
            ref_rows,
            [usable_w * 0.33, usable_w * 0.21, usable_w * 0.10, usable_w * 0.15, usable_w * 0.21],
            right_cols=(2, 3),
        ))
        empty_note = Table(
            [[p(
                "Empty-region rule: Under BraTS All-State scoring, when neither the reference annotation nor the model marks a region (Both empty), correctly predicting absence earns Dice 1.000. Boundary distance (HD95 in mm) requires surfaces in both masks and is unavailable (—) whenever either mask is empty.",
                s_small,
            )]],
            colWidths=[usable_w],
        )
        empty_note.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), sky_bg),
            ("BOX", (0, 0), (-1, -1), 0.6, sky_border),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ]))
        story.extend([Spacer(1, 5), empty_note])
    else:
        story.append(p(
            result.get("reference_error")
            or "No reference annotation was supplied for this scan, so overlap (Dice) and boundary distance (HD95 in mm) cannot be computed.",
            s_body,
        ))

    story[reference_start:] = [KeepTogether(story[reference_start:])]

    # 6. Section 3: Cross-Model Agreement (when >= 2 completed predictions exist for the same run)
    peers = completed_predictions(job["batch_id"])
    if len(peers) >= 2:
        story.append(p("3. Cross-Model Agreement Summary (Same Scan)", s_h2))
        try:
            agg = run_agreement(job["batch_id"])
            pairs = agreement(job_id)
            fg_str = "All masks empty" if agg["foreground_agreement"] is None else f"{agg['foreground_agreement'] * 100:.1f}%"
            story.append(p(
                f"Across all {agg['model_count']} completed models on {job['case_id']}: predicted-region foreground consensus is {fg_str} (whole-scan agreement including background: {agg['whole_volume_agreement'] * 100:.2f}%). Agreement measures model consistency, not accuracy.",
                s_body,
            ))
            pair_rows = [
                [
                    p(f"{name} vs. {MODELS[row['model']][0]}", s_cell),
                    p("Both masks empty" if row["foreground_agreement"] is None else f"{row['foreground_agreement'] * 100:.1f}%", s_mono),
                ]
                for row in pairs
            ]
            story.append(styled_table(
                ["Model pair", "Foreground label agreement"],
                pair_rows,
                [usable_w * 0.65, usable_w * 0.35],
                right_cols=(1,),
            ))
        except Exception:
            log.debug("Skipping agreement section in PDF for job %s", job_id, exc_info=True)

    # Put provenance with the scan and volume summary, before the reference section.
    sec_num = "4" if len(peers) >= 2 else "3"
    story.append(p(f"{sec_num}. Plain-Language Glossary", s_h2))
    for term, meaning in GUIDE["terms"].items():
        story.append(Paragraph(f"<b>{escape(term)}:</b> {escape(meaning)}", s_small))

    prov_box = Table(
        [[
            Paragraph(
                f"<b>Checkpoint SHA-256:</b> <font name='Courier'>{escape(result['checkpoint_sha256'])}</font><br/>"
                "<b>Scope:</b> Research use only. Measurements describe an automated Fold 0 development mask in native MRI space. "
                "Clinical diagnosis, Grad-CAM/XAI explanations, model ensembling, and atlas-based surgical-risk assessment are outside the scope of this report.",
                s_small,
            )
        ]],
        colWidths=[usable_w],
    )
    prov_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), brand_bg),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#BFDBFE")),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story[reference_start:reference_start] = [Spacer(1, 5), prov_box]

    def footer(page, doc):
        page.saveState()
        page.setStrokeColor(slate_200)
        page.setLineWidth(0.5)
        page.line(doc.leftMargin, 12 * mm, page_w - doc.rightMargin, 12 * mm)
        page.setFont("Helvetica", 8)
        page.setFillColor(colors.HexColor("#49617E"))
        page.drawString(doc.leftMargin, 8.2 * mm, f"CranioVision · Research use only — not for clinical diagnosis · {job['case_id']} ({name})")
        page.drawRightString(page_w - doc.rightMargin, 8.2 * mm, f"Page {doc.page}")
        page.restoreState()

    document.build(story, onFirstPage=footer, onLaterPages=footer)
    disposition = "inline" if inline else "attachment"
    return Response(buffer.getvalue(), media_type="application/pdf", headers={
        "Content-Disposition": f'{disposition}; filename="{job["case_id"]}-{job["model"]}-research.pdf"',
    })


def completed_predictions(run_id: str):
    with lock:
        return [
            (key, item["model"]) for key, item in jobs.items()
            if item["batch_id"] == run_id and item["status"] == "completed"
        ]


@router.get("/runs/{run_id}/agreement")
def run_agreement(run_id: str):
    peers = completed_predictions(run_id)
    if len(peers) < 2:
        raise HTTPException(409, "At least two predictions must finish.")
    base = np.asarray(nib.load(OUTPUT / peers[0][0] / "prediction.nii.gz").dataobj)
    foreground = base > 0
    unanimous = np.ones(base.shape, dtype=bool)
    for job_id, _ in peers[1:]:
        labels = np.asarray(nib.load(OUTPUT / job_id / "prediction.nii.gz").dataobj)
        foreground |= labels > 0
        unanimous &= labels == base
    return {
        "model_count": len(peers),
        "whole_volume_agreement": float(unanimous.mean()),
        "foreground_agreement": float(unanimous[foreground].mean()) if foreground.any() else None,
    }


@router.get("/jobs/{job_id}/agreement")
def agreement(job_id: str):
    job = get_job(job_id, completed=True)
    peers = completed_predictions(job["batch_id"])
    prediction = np.asarray(nib.load(OUTPUT / job_id / "prediction.nii.gz").dataobj)
    rows = []
    for key, model in peers:
        if key == job_id:
            continue
        other = np.asarray(nib.load(OUTPUT / key / "prediction.nii.gz").dataobj)
        foreground = (prediction > 0) | (other > 0)
        rows.append({
            "model": model,
            "foreground_agreement": float(np.mean(prediction[foreground] == other[foreground])) if foreground.any() else None,
        })
    return rows


@router.get("/jobs/{job_id}/slice")
def slice_png(job_id: str, axis: int, index: int, overlay: bool = True, opacity: float = 0.65,
              disagreement: bool = False):
    job = get_job(job_id, completed=True)
    if axis not in (0, 1, 2) or not 0 <= index < job["result"]["shape"][axis]:
        raise HTTPException(422, "Slice index is outside the source grid.")
    if not 0 <= opacity <= 1:
        raise HTTPException(422, "Overlay opacity must be between 0 and 1.")
    selection = [slice(None)] * 3
    selection[axis] = index
    selection = tuple(selection)
    source = nib.load(job["paths"]["t1c"])
    plane = np.rot90(np.asarray(source.dataobj[selection], dtype=np.float32))
    foreground = plane[plane != 0]
    low, high = np.percentile(foreground, (1, 99)) if foreground.size else (0.0, 1.0)
    gray = np.clip((plane - low) / max(high - low, 1e-6), 0, 1) * 255
    gray[plane == 0] = 0
    pixels = np.repeat(gray[..., None], 3, axis=2)
    if disagreement:
        peers = completed_predictions(job["batch_id"])
        if len(peers) < 2:
            raise HTTPException(409, "At least two predictions must finish.")
        labels = np.asarray(nib.load(OUTPUT / job_id / "prediction.nii.gz").dataobj[selection])
        difference = np.zeros(labels.shape, dtype=bool)
        for peer, _ in peers:
            if peer != job_id:
                other = np.asarray(nib.load(OUTPUT / peer / "prediction.nii.gz").dataobj[selection])
                difference |= labels != other
        region = np.rot90(difference)
        pixels[region] = pixels[region] * (1 - opacity) + np.array([244, 114, 182]) * opacity
    elif overlay:
        mask = nib.load(OUTPUT / job_id / "prediction.nii.gz")
        labels = np.rot90(np.asarray(mask.dataobj[selection]))
        for entry in job["result"]["classes"]:
            region = labels == entry["value"]
            color = np.asarray(ImageColor.getrgb(entry["color"]))
            pixels[region] = pixels[region] * (1 - opacity) + color * opacity
    image = Image.fromarray(pixels.astype(np.uint8))
    spacing = np.delete(nib.affines.voxel_sizes(source.affine), axis)
    scaled = np.array(image.size) * spacing / spacing.min()
    scaled *= min(1.0, 768 / scaled.max())
    image = image.resize(tuple(np.maximum(1, scaled.round().astype(int))), Image.Resampling.NEAREST)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return Response(buffer.getvalue(), media_type="image/png", headers={"Cache-Control": "no-store"})


@router.get("/jobs/{job_id}/surfaces")
def surfaces(job_id: str):
    from services.mesh_extractor import extract_class_mesh, extract_patient_brain_shell_mesh

    job = get_job(job_id, completed=True)
    prediction = nib.load(OUTPUT / job_id / "prediction.nii.gz")
    labels = np.asarray(prediction.dataobj)
    brain, _ = extract_patient_brain_shell_mesh(job["paths"]["t1c"])
    meshes = [
        (brain, "Brain outline", "#a8bad5", 0.13),
        *[
            (extract_class_mesh(labels, entry["value"], prediction.affine), entry["code"], entry["color"], 0.85)
            for entry in job["result"]["classes"] if entry["volume_ml"] > 0
        ],
    ]
    return [
        {"name": name, "color": color, "opacity": opacity, "bounds": mesh.bounds.tolist(),
         "vertices": mesh.vertices.T.tolist(), "faces": mesh.faces.T.tolist()}
        for mesh, name, color, opacity in meshes if mesh is not None
    ]
