"""Local research prototype API for the corrected five-label models."""
from __future__ import annotations

import io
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
DATA = Path(os.getenv("CRANIOVISION_DATA_DIR", str(ROOT / "data/raw/BraTS2024_small_dataset")))
OUTPUT = Path(os.getenv("CRANIOVISION_JOB_DIR", str(ROOT / "outputs/prototype_jobs")))
FOLD = load_verified_manifest_v2()["folds"][0]
LOCKED_GROUPS = {case.rsplit("-", 1)[0].casefold() for case in FOLD["test_cases"]}
UPLOAD_NAME = re.compile(r"([a-zA-Z0-9][a-zA-Z0-9_-]{0,127})-(t1n|t1c|t2w|t2f)(\.nii(?:\.gz)?)", re.I)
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


def execute(job_id: str, model: str, case_id: str, paths: dict[str, Path]) -> None:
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
        with lock:
            jobs[job_id].update(status="completed", result=result)


def submit(job_id: str, model: str, case_id: str, paths: dict[str, Path]):
    with lock:
        jobs[job_id] = {"status": "queued", "model": model, "case_id": case_id, "paths": paths}
    worker.submit(execute, job_id, model, case_id, paths)
    return {"id": job_id}


@router.post("/demo-cases/{case_id}", status_code=202)
def run_demo(case_id: str, model: str = Form(...)):
    check_model(model)
    paths = demo_paths(case_id)
    job_id = uuid4().hex
    (OUTPUT / job_id).mkdir(parents=True)
    return submit(job_id, model, case_id, paths)


@router.post("/upload", status_code=202)
def upload(model: str = Form(...), files: list[UploadFile] = File(...)):
    check_model(model)
    if len(files) != 4:
        raise HTTPException(422, "Upload exactly four MRI modalities.")
    matches = [UPLOAD_NAME.fullmatch(item.filename or "") for item in files]
    if any(match is None for match in matches):
        raise HTTPException(422, "Use case-t1n, case-t1c, case-t2w and case-t2f NIfTI filenames.")
    case_ids = {match[1].casefold() for match in matches}
    modalities = {match[2].lower() for match in matches}
    if len(case_ids) != 1 or modalities != set(MODALITY_ORDER_V2):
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
    return submit(job_id, model, case_id, paths)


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
    return {key: value for key, value in job.items() if key != "paths"}


@router.get("/jobs/{job_id}/prediction")
def download(job_id: str):
    job = get_job(job_id, completed=True)
    return FileResponse(OUTPUT / job_id / "prediction.nii.gz", filename=f"{job['case_id']}-{job['model']}-seg.nii.gz")


@router.get("/jobs/{job_id}/slice")
def slice_png(job_id: str, axis: int, index: int, overlay: bool = True):
    job = get_job(job_id, completed=True)
    if axis not in (0, 1, 2) or not 0 <= index < job["result"]["shape"][axis]:
        raise HTTPException(422, "Slice index is outside the source grid.")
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
    if overlay:
        mask = nib.load(OUTPUT / job_id / "prediction.nii.gz")
        labels = np.rot90(np.asarray(mask.dataobj[selection]))
        for entry in job["result"]["classes"]:
            region = labels == entry["value"]
            color = np.asarray(ImageColor.getrgb(entry["color"]))
            pixels[region] = pixels[region] * 0.35 + color * 0.65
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
        {"name": name, "color": color, "opacity": opacity,
         "vertices": mesh.vertices.T.tolist(), "faces": mesh.faces.T.tolist()}
        for mesh, name, color, opacity in meshes if mesh is not None
    ]
