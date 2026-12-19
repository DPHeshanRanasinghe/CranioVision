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


@router.get("/jobs/{job_id}/report")
def report(job_id: str):
    from xml.sax.saxutils import escape

    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Table, TableStyle

    job = get_job(job_id, completed=True)
    result = job["result"]
    name, checkpoint, _, _ = MODELS[job["model"]]
    mri = nib.load(job["paths"]["t1n"])
    spacing = " × ".join(f"{value:.3f}" for value in nib.affines.voxel_sizes(mri.affine))
    buffer = io.BytesIO()
    document = SimpleDocTemplate(buffer, pagesize=A4, topMargin=46, bottomMargin=46,
                                 title="CranioVision | Research segmentation report")
    styles = getSampleStyleSheet()
    story = []

    def paragraph(text, style="BodyText"):
        return Paragraph(escape(text), styles[style])

    def table(headers, rows, widths):
        grid = Table([headers, *rows], colWidths=widths, repeatRows=1, hAlign="LEFT")
        grid.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eaf1fb")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ("LINEBELOW", (0, 0), (-1, -1), 0.35, colors.HexColor("#d9e3f0")),
        ]))
        return grid

    volumes = {item["code"]: item["volume_ml"] for item in result["classes"]}
    volumes["TC"] = volumes.get("ET", 0) + volumes.get("NETC", 0)
    volumes["WT"] = volumes["TC"] + volumes.get("SNFH", 0)
    story.extend([
        paragraph("CranioVision", "Title"),
        paragraph("Post-treatment glioma MRI | Research segmentation report", "Heading2"),
        paragraph(f"Case: {job['case_id']}"),
        paragraph(f"Model: {name} | {checkpoint} | Device: {result['device'].upper()}"),
        paragraph(f"Original scan grid: {' × '.join(map(str, result['shape']))} voxels | Voxel spacing: {spacing} mm"),
        paragraph("Predicted volume breakdown", "Heading2"),
        paragraph("Four separately colored compartments and two combined regions. Whole tumor region and tumor core exclude the surgical cavity. Combined regions overlap their component labels and should not be added again."),
        table(["Region", "Predicted volume (mL)"],
              [[paragraph(f"{code} · {GUIDE['regions'][code][0]}"), f"{volumes[code]:.2f}"]
               for code in ("WT", "TC", *[item["code"] for item in result["classes"]])], [272, 145]),
        paragraph("Comparison with the reference annotation", "Heading2"),
    ])
    if "reference_dice" in result:
        rows = []
        for code, score in result["reference_dice"].items():
            detail = result.get("reference_regions", {}).get(code, {})
            distance = detail.get("hd95_mm")
            state = "—"
            if detail:
                state = {(True, True): "Both present", (False, False): "Both empty",
                         (False, True): "Prediction empty", (True, False): "Reference empty"}[
                             detail["pred_present"], detail["ref_present"]]
            rows.append([f"{code} ({GUIDE['regions'][code][0]})", f"{score:.3f}",
                         f"{distance:.2f}" if distance is not None else "—", state])
        rows = [[paragraph(row[0]), *row[1:]] for row in rows]
        story.extend([
            paragraph(f"Macro-4 All-State Dice: {result['macro4_dice']:.3f}. This is a single-scan overlap score."),
            table(["Region", "Dice", "HD95 (mm)", "Region status"], rows, [217, 43, 75, 90]),
            paragraph("A dash indicates an unavailable distance. Both-empty Dice is counted as 1 and has no boundary distance."),
        ])
    else:
        story.append(paragraph(result.get("reference_error") or "No reference annotation was available for this case."))
    story.extend([
        paragraph("How to read this report", "Heading2"),
        *(paragraph(f"{code} ({term}): {meaning}") for code, (term, meaning) in GUIDE["regions"].items()),
        *(paragraph(f"{term}: {meaning}") for term, meaning in GUIDE["terms"].items()),
        paragraph("Provenance and scope", "Heading2"),
        paragraph(f"Checkpoint SHA-256 (file fingerprint): {result['checkpoint_sha256']}"),
        paragraph("Research use only. Values describe an automated mask. Clinical interpretation and surgical-risk assessment are outside the scope of this report."),
    ])

    def footer(page, doc):
        page.setFont("Helvetica", 9)
        page.setFillColor(colors.HexColor("#49617e"))
        page.drawString(doc.leftMargin, 25, "CranioVision • Research use only")
        page.drawRightString(A4[0] - doc.rightMargin, 25, str(doc.page))

    document.build(story, onFirstPage=footer, onLaterPages=footer)
    return Response(buffer.getvalue(), media_type="application/pdf", headers={
        "Content-Disposition": f'attachment; filename="{job["case_id"]}-{job["model"]}-research.pdf"',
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
