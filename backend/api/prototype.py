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

from services.case_report_pdf import build_case_comparison_pdf_from_run
from services.corrected_inference import (
    GRADCAM_MODELS,
    MODELS,
    compute_model_gradcam,
    model_files,
    predict,
)
from src.cranovision.data.preprocessing_v2 import (
    MODALITY_ORDER_V2, load_verified_manifest_v2, resolve_case_paths_v2,
)

router = APIRouter()
log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
GUIDE = json.loads((ROOT / "data/measurement_guide.json").read_text(encoding="utf-8"))
DATA = Path(os.getenv("CRANIOVISION_DATA_DIR", str(ROOT / "data/raw/BraTS2024_small_dataset")))
OUTPUT = Path(os.getenv("CRANIOVISION_JOB_DIR", str(ROOT / "outputs/prototype_jobs")))
ATLAS_TEMPLATE_DIR = Path(
    os.getenv("CRANIOVISION_ATLAS_TEMPLATE_DIR", str(ROOT / "outputs/atlas_registration_feasibility/templates"))
)
ATLAS_CACHE_DIR = Path(
    os.getenv("CRANIOVISION_ATLAS_CACHE_DIR", str(ROOT / "outputs/atlas_registration_feasibility/cache"))
)
FOLD = load_verified_manifest_v2()["folds"][0]
LOCKED_GROUPS = {case.rsplit("-", 1)[0].casefold() for case in FOLD["test_cases"]}
UPLOAD_NAME = re.compile(r"([a-zA-Z0-9][a-zA-Z0-9_-]{0,127})-(t1n|t1c|t2w|t2f|seg)(\.nii(?:\.gz)?)", re.I)
UPLOAD_LIMIT = 128 * 1024**2
worker = ThreadPoolExecutor(max_workers=1)
lock = Lock()
jobs: dict[str, dict] = {}
run_atlas: dict[str, dict] = {}
_mni6_brain_shell_cache: dict[str, object] = {}
VALID_GRADCAM_CLASSES = (1, 2, 3, 4)
VALID_VIEW_SPACES = ("patient", "template")


def available(model_id: str) -> bool:
    files = model_files(model_id)
    return bool(files) and all(path.is_file() for path in files)


@router.get("/models")
def models():
    return [
        {
            "id": key,
            "name": name,
            "checkpoint": checkpoint,
            "available": available(key),
            "gradcam_supported": key in GRADCAM_MODELS,
            "gradcam_target_layer": GRADCAM_MODELS[key]["target_layer"] if key in GRADCAM_MODELS else None,
            "gradcam_approx_cpu_seconds": GRADCAM_MODELS[key]["approx_cpu_seconds"] if key in GRADCAM_MODELS else None,
        }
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
    return {key: value for key, value in job.items() if key not in {"paths", "reference", "gradcam", "atlas_context"}}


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


def _build_pdf_atlas_context(run_id: str, run_jobs: dict[str, dict]) -> dict | None:
    """Build read-only atlas summary for the case PDF strictly from already-completed QC-verified state."""
    with lock:
        entry = run_atlas.get(run_id)
        entry_copy = entry.copy() if entry is not None else None
    if entry_copy is None:
        return None
    state = entry_copy.get("state")
    if state == "failed":
        return {"verified": False, "reason": entry_copy.get("error") or "Standard-brain registration failed"}
    if state != "completed":
        return None
    reg_res = entry_copy.get("result") or {}
    qc = reg_res.get("qc") or {}
    if not qc.get("qc_passed"):
        reasons = qc.get("failure_reasons") or ["Registration QC failed"]
        return {"verified": False, "reason": "; ".join(str(r) for r in reasons)}

    metrics = qc.get("metrics") or {}
    jac = metrics.get("jacobian") or {}
    qc_summary: dict[str, str] = {}
    if metrics.get("whole_brain_dice") is not None:
        qc_summary["Whole-brain Dice"] = f"{float(metrics['whole_brain_dice']):.3f}"
    if metrics.get("healthy_brain_dice") is not None:
        qc_summary["Healthy Dice"] = f"{float(metrics['healthy_brain_dice']):.3f}"
    if metrics.get("healthy_ncc") is not None:
        qc_summary["Healthy NCC"] = f"{float(metrics['healthy_ncc']):.3f}"
    if metrics.get("brain_centroid_shift_mm") is not None:
        qc_summary["Centroid shift"] = f"{float(metrics['brain_centroid_shift_mm']):.2f} mm"
    if jac.get("pct_nonpositive_healthy") is not None:
        qc_summary["Non-pos det(J)"] = f"{float(jac['pct_nonpositive_healthy']):.3f}%"
    if jac.get("min_det_j_healthy") is not None:
        qc_summary["Min det(J)"] = f"{float(jac['min_det_j_healthy']):.3f}"

    regions_rows: list[dict[str, str]] = []
    # Prefer already-cached per-job atlas_context (nnU-Net first, then others) — pure read-only
    preferred_jobs = sorted(
        run_jobs.values(),
        key=lambda j: (0 if j.get("model") == "nnunet" else 1 if j.get("model") == "attention_unet" else 2),
    )
    for j in preferred_jobs:
        ctx = j.get("atlas_context")
        if not isinstance(ctx, dict) or not ctx.get("atlas_available"):
            continue
        model_label = MODELS.get(str(j.get("model")), (str(j.get("model")),))[0]
        comp_map = ctx.get("compartments") or {}
        for comp_code in ("ET", "NETC", "SNFH", "RC"):
            comp = comp_map.get(comp_code)
            if not isinstance(comp, dict) or not comp.get("present"):
                continue
            lat = str((comp.get("hemisphere") or {}).get("lateralization") or "—").replace("_", " ").title()
            for bucket in ("top_cortical_regions", "top_subcortical_regions"):
                for hit in (comp.get(bucket) or [])[:2]:
                    regions_rows.append({
                        "region": str(hit.get("region_name") or "—"),
                        "hemisphere": lat,
                        "compartment": f"{comp_code} ({model_label})",
                        "overlap_summary": f"{float(hit.get('pct_of_compartment', 0.0)):.1f}% of {comp_code}",
                    })
        if regions_rows:
            break

    return {
        "verified": True,
        "template_edition": "MNI152NLin6Asym (1 mm LAS)",
        "atlas_name": "FSL Harvard-Oxford Cortical & Subcortical",
        "threshold": "maxprob-thr25 (25%)",
        "method": "Lesion/Cavity-Masked ANTs SyN (cached)",
        "qc_metrics": qc_summary,
        "regions": regions_rows[:8],
    }


def _run_report_response(run_id: str, *, inline: bool = False) -> Response:
    with lock:
        matching: dict[str, dict] = {}
        for key, item in jobs.items():
            if item.get("batch_id") == run_id or key == run_id:
                snap = item.copy()
                if "gradcam" in item and isinstance(item["gradcam"], dict):
                    snap["gradcam"] = {k: v.copy() for k, v in item["gradcam"].items()}
                matching[key] = snap
    if not matching:
        raise HTTPException(404, "This run is unavailable. Start a new case if the local server restarted.")

    first_job = next(iter(matching.values()))
    case_id = str(first_job["case_id"])
    atlas_ctx = _build_pdf_atlas_context(run_id, matching)
    availability = {model_id: available(model_id) for model_id in MODELS}

    pdf_bytes = build_case_comparison_pdf_from_run(
        run_id=run_id,
        run_jobs=matching,
        output_dir=OUTPUT,
        guide=GUIDE,
        atlas_context=atlas_ctx,
        model_availability=availability,
    )
    disposition = "inline" if inline else "attachment"
    return Response(
        pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'{disposition}; filename="{case_id}-case-comparison-research.pdf"',
            "Cache-Control": "no-store",
        },
    )


@router.get("/runs/{run_id}/report")
def run_report(run_id: str, inline: bool = False):
    """Standalone comprehensive case-level comparison PDF covering all 3 models (or explicit partial status)."""
    return _run_report_response(run_id, inline=inline)


@router.get("/jobs/{job_id}/report")
def report(job_id: str, inline: bool = False):
    """Unified case-level comparison PDF for the run containing ``job_id``."""
    job = get_job(job_id, completed=True)
    return _run_report_response(job["batch_id"], inline=inline)


def _serialize_atlas_state(entry: dict | None) -> dict:
    if entry is None:
        return {"state": "idle"}
    state = entry.get("state", "idle")
    payload: dict = {"state": state, "method": entry.get("method", "syn_masked")}
    if state == "failed":
        payload["error"] = entry.get("error", "Standard-brain registration failed.")
        return payload
    if state != "completed":
        return payload

    res = entry.get("result") or {}
    qc = res.get("qc") or {}
    meta = res.get("metadata") or {}
    prov = meta.get("template_and_atlas_provenance") or {}
    grid = prov.get("canonical_grid") or {}
    payload.update({
        "case_id": res.get("case_id"),
        "from_cache": bool(res.get("from_cache", False)),
        "elapsed_seconds": meta.get("elapsed_seconds"),
        "qc_passed": bool(qc.get("qc_passed", False)),
        "suppress_atlas_interpretation": bool(qc.get("suppress_atlas_interpretation", True)),
        "qc": qc,
        "template_shape": list(grid.get("shape", [182, 218, 182])),
        "template_orientation": list(grid.get("axcodes", "LAS")),
        "template_edition": prov.get("template_edition", "MNI152NLin6Asym (1 mm LAS)"),
        "atlas_edition": prov.get("atlas_edition", "FSL Harvard-Oxford Cortical & Subcortical maxprob-thr25-1mm"),
        "probability_threshold_pct": prov.get("atlas_probability_threshold_pct", 25),
        "atlas_license": prov.get("atlas_license", "FSL Academic / Non-Commercial License"),
        "disclaimer": prov.get("exploratory_disclaimer", "Exploratory anatomical context only; not for clinical localization or surgical risk assessment."),
    })
    return payload


def _execute_atlas_registration(run_id: str, case_id: str, t1n_path: Path, lesion_mask_path: Path | None) -> None:
    os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "4")
    from src.cranovision.atlas.registration_v2 import register_patient_to_mni_v2

    with lock:
        run_atlas[run_id] = {"state": "running", "method": "syn_masked", "case_id": case_id}
    try:
        res = register_patient_to_mni_v2(
            case_id=case_id,
            t1_path=t1n_path,
            lesion_mask_path=lesion_mask_path,
            method="syn_masked",
            cache_dir=ATLAS_CACHE_DIR,
            template_dir=ATLAS_TEMPLATE_DIR,
            use_cache=True,
            enforce_outer_test_lock=True,
        )
    except Exception as exc:
        log.exception("Standard-brain registration failed for run %s", run_id)
        message = str(exc) if isinstance(exc, (ValueError, PermissionError, FileNotFoundError)) else (
            "Standard-brain registration failed. Check the local server log."
        )
        with lock:
            run_atlas[run_id] = {"state": "failed", "method": "syn_masked", "case_id": case_id, "error": message}
    else:
        with lock:
            run_atlas[run_id] = {"state": "completed", "method": "syn_masked", "case_id": case_id, "result": res}


@router.post("/runs/{run_id}/atlas")
def start_run_atlas(run_id: str, response: Response):
    """Opt-in asynchronous lesion/cavity-masked SyN registration to MNI152NLin6Asym with QC gate."""
    with lock:
        initial = jobs.get(run_id)
        if initial is None or initial["batch_id"] != run_id:
            raise HTTPException(404, "This run is unavailable. Start a new case if the local server restarted.")
        case_id = str(initial["case_id"])
        t1n_path = initial["paths"]["t1n"]
        # Use an already-completed model prediction for lesion/cavity cost-function masking (never ground truth)
        completed_for_run = [
            (key, item["model"]) for key, item in jobs.items()
            if item["batch_id"] == run_id and item["status"] == "completed"
        ]
        existing = run_atlas.get(run_id)
        if existing and existing.get("state") == "completed":
            response.status_code = 200
            return _serialize_atlas_state(existing)
        if existing and existing.get("state") in ("queued", "running"):
            response.status_code = 202
            return _serialize_atlas_state(existing)
        entry = {"state": "queued", "method": "syn_masked", "case_id": case_id}
        run_atlas[run_id] = entry

    if case_id.casefold() in LOCKED_GROUPS or case_id.rsplit("-", 1)[0].casefold() in LOCKED_GROUPS:
        with lock:
            run_atlas.pop(run_id, None)
        raise HTTPException(403, "This case belongs to a locked Fold 0 outer-test group.")

    lesion_mask_path: Path | None = None
    if completed_for_run:
        priority = {"nnunet": 0, "attention_unet": 1, "swin_unetr": 2}
        best_jid = min(completed_for_run, key=lambda pair: priority.get(pair[1], 9))[0]
        candidate = OUTPUT / best_jid / "prediction.nii.gz"
        if candidate.is_file():
            lesion_mask_path = candidate

    worker.submit(_execute_atlas_registration, run_id, case_id, t1n_path, lesion_mask_path)
    with lock:
        current = run_atlas.get(run_id, entry).copy()
    response.status_code = 200 if current.get("state") == "completed" else 202
    return _serialize_atlas_state(current)


@router.get("/runs/{run_id}/atlas")
def get_run_atlas(run_id: str):
    """Return standard-brain registration & QC status for ``run_id``."""
    with lock:
        initial = jobs.get(run_id)
        if initial is None or initial["batch_id"] != run_id:
            raise HTTPException(404, "This run is unavailable. Start a new case if the local server restarted.")
        entry = run_atlas.get(run_id)
        entry_copy = entry.copy() if entry is not None else None
    return _serialize_atlas_state(entry_copy)


def _require_verified_atlas(run_id: str) -> dict:
    with lock:
        entry = run_atlas.get(run_id)
        entry_copy = entry.copy() if entry is not None else None
    if not entry_copy or entry_copy.get("state") != "completed":
        raise HTTPException(409, "Run standard-brain registration for this scan before opening Standard Brain view.")
    reg_res = entry_copy.get("result") or {}
    if not (reg_res.get("qc") or {}).get("qc_passed", False):
        raise HTTPException(
            409,
            "Standard-brain registration did not pass independent alignment QC; template view and atlas context are suppressed.",
        )
    return reg_res


def _ensure_template_prediction_path(job_id: str, reg_result: dict) -> Path:
    import ants
    from src.cranovision.atlas.registration_v2 import apply_cached_registration_v2

    out_path = OUTPUT / job_id / "prediction_mni6.nii.gz"
    if out_path.is_file():
        return out_path
    warped = apply_cached_registration_v2(
        reg_result,
        OUTPUT / job_id / "prediction.nii.gz",
        volume_type="discrete_mask",
        direction="forward",
        template_dir=ATLAS_TEMPLATE_DIR,
    )
    tmp_path = OUTPUT / job_id / f".prediction_mni6.{uuid4().hex}.nii.gz"
    ants.image_write(warped, str(tmp_path))
    os.replace(tmp_path, out_path)
    return out_path


@router.get("/jobs/{job_id}/atlas-context")
def job_atlas_context(job_id: str):
    """Return QC-gated exploratory Harvard-Oxford anatomical context for one completed model prediction."""
    from src.cranovision.atlas.registration_v2 import compute_exploratory_atlas_context_v2

    job = get_job(job_id, completed=True)
    with lock:
        atlas_entry = run_atlas.get(job["batch_id"])
        atlas_copy = atlas_entry.copy() if atlas_entry is not None else None
    if not atlas_copy or atlas_copy.get("state") != "completed":
        raise HTTPException(409, "Run standard-brain registration for this scan before requesting atlas context.")

    reg_result = atlas_copy["result"]
    ctx = compute_exploratory_atlas_context_v2(
        native_mask_path=OUTPUT / job_id / "prediction.nii.gz",
        registration_result=reg_result,
    )
    ctx["model"] = job["model"]
    ctx["model_name"] = MODELS[job["model"]][0]
    with lock:
        if job_id in jobs:
            jobs[job_id]["atlas_context"] = ctx
    return ctx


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


def _gradcam_colormap_rgb(values: np.ndarray) -> np.ndarray:
    """Map normalized [0, 1] heatmap values to a perceptual dark-red -> orange -> yellow RGB palette."""
    v = np.clip(values, 0.0, 1.0)[..., None]
    # Piecewise linear stops: 0.0->(120,10,40), 0.35->(220,50,32), 0.7->(250,155,20), 1.0->(255,250,165)
    r = np.where(v < 0.35, 120 + (100 / 0.35) * v, np.where(v < 0.70, 220 + (30 / 0.35) * (v - 0.35), 250 + (5 / 0.30) * (v - 0.70)))
    g = np.where(v < 0.35, 10 + (40 / 0.35) * v, np.where(v < 0.70, 50 + (105 / 0.35) * (v - 0.35), 155 + (95 / 0.30) * (v - 0.70)))
    b = np.where(v < 0.35, 40 - (8 / 0.35) * v, np.where(v < 0.70, 32 - (12 / 0.35) * (v - 0.35), 20 + (145 / 0.30) * (v - 0.70)))
    return np.concatenate([r, g, b], axis=-1)


def _check_gradcam_request(job: dict, target_class: int) -> None:
    if job["model"] not in GRADCAM_MODELS:
        model_label = MODELS.get(job["model"], (job["model"],))[0]
        raise HTTPException(
            422,
            f"Experimental Grad-CAM is enabled only for Attention U-Net M3E and nnU-Net v2. "
            f"It is withheld for {model_label} and is never shared across models.",
        )
    if target_class not in VALID_GRADCAM_CLASSES:
        raise HTTPException(422, "target_class must be one of 1 (NETC), 2 (SNFH), 3 (ET), or 4 (RC).")


def _execute_gradcam(job_id: str, target_class: int) -> None:
    with lock:
        job = jobs.get(job_id)
        if job is None:
            return
        gc_store = job.setdefault("gradcam", {})
        gc_store[target_class] = {"state": "running", "target_class": target_class}
        paths = job["paths"]
        case_id = job["case_id"]
        model_id = job["model"]
    pred_path = OUTPUT / job_id / "prediction.nii.gz"
    out_path = OUTPUT / job_id / f"gradcam_cls{target_class}.nii.gz"
    try:
        result = compute_model_gradcam(model_id, paths, pred_path, case_id, target_class, out_path)
    except Exception as exc:
        log.exception("Grad-CAM failed for job %s class %s", job_id, target_class)
        message = str(exc) if isinstance(exc, ValueError) else "Grad-CAM computation failed. Check the local server log."
        with lock:
            if job_id in jobs:
                jobs[job_id].setdefault("gradcam", {})[target_class] = {
                    "state": "failed", "target_class": target_class, "error": message,
                }
    else:
        with lock:
            if job_id in jobs:
                jobs[job_id].setdefault("gradcam", {})[target_class] = {
                    "state": "completed", "target_class": target_class, "result": result,
                }


@router.post("/jobs/{job_id}/gradcam")
def start_gradcam(job_id: str, target_class: int, response: Response):
    job = get_job(job_id, completed=True)
    _check_gradcam_request(job, target_class)
    with lock:
        gc_store = jobs[job_id].setdefault("gradcam", {})
        existing = gc_store.get(target_class)
        if existing and existing["state"] == "completed":
            response.status_code = 200
            return existing.copy()
        if existing and existing["state"] in ("queued", "running"):
            response.status_code = 202
            return existing.copy()
        entry = {"state": "queued", "target_class": target_class}
        gc_store[target_class] = entry
    worker.submit(_execute_gradcam, job_id, target_class)
    with lock:
        current = jobs[job_id].get("gradcam", {}).get(target_class, entry).copy()
    response.status_code = 200 if current["state"] == "completed" else 202
    return current


@router.get("/jobs/{job_id}/gradcam/{target_class}")
def gradcam_status(job_id: str, target_class: int):
    job = get_job(job_id, completed=True)
    _check_gradcam_request(job, target_class)
    with lock:
        entry = jobs[job_id].get("gradcam", {}).get(target_class)
        if entry is None:
            return {"state": "idle", "target_class": target_class}
        return entry.copy()


@router.get("/jobs/{job_id}/gradcam/{target_class}/surfaces")
def gradcam_surfaces(job_id: str, target_class: int, threshold: float = 0.35):
    """Extract Plotly-ready nested 3D scalar Grad-CAM isosurfaces directly from saved native float32 NIfTI."""
    from src.cranovision.inference.gradcam_3d_v2 import extract_gradcam_3d_isosurfaces_v2

    job = get_job(job_id, completed=True)
    _check_gradcam_request(job, target_class)
    if not (0.05 <= threshold <= 0.95):
        raise HTTPException(422, "threshold must be between 0.05 and 0.95.")
    with lock:
        gc_entry = jobs[job_id].get("gradcam", {}).get(target_class)
        gc_copy = gc_entry.copy() if gc_entry is not None else None
    if not gc_copy or gc_copy.get("state") != "completed":
        raise HTTPException(409, "Generate Grad-CAM for this class before requesting 3D attribution surfaces.")

    gc_result = gc_copy.get("result") or {}
    hm_path = OUTPUT / job_id / f"gradcam_cls{target_class}.nii.gz"
    return extract_gradcam_3d_isosurfaces_v2(
        heatmap_nifti_path=hm_path,
        threshold=float(threshold),
        target_class=target_class,
        model_id=job["model"],
        target_layer=str(gc_result.get("target_layer") or GRADCAM_MODELS[job["model"]]["target_layer"]),
        status=str(gc_result.get("status") or "ok"),
        status_reason=str(gc_result.get("status_reason") or ""),
    )


@router.get("/jobs/{job_id}/slice")
def slice_png(
    job_id: str,
    axis: int,
    index: int,
    overlay: bool = True,
    opacity: float = 0.65,
    disagreement: bool = False,
    gradcam_class: int | None = None,
    space: str = "patient",
):
    job = get_job(job_id, completed=True)
    if space not in VALID_VIEW_SPACES:
        raise HTTPException(422, "space must be 'patient' or 'template'.")
    if axis not in (0, 1, 2):
        raise HTTPException(422, "Axis must be 0, 1, or 2.")
    if not 0 <= opacity <= 1:
        raise HTTPException(422, "Overlay opacity must be between 0 and 1.")
    if disagreement and gradcam_class is not None:
        raise HTTPException(422, "Cannot combine disagreement and Grad-CAM overlays in one slice.")

    if space == "template":
        if gradcam_class is not None:
            raise HTTPException(
                422,
                "Standard-template Grad-CAM is not yet verified. Switch to Patient Native space to inspect Grad-CAM.",
            )
        if disagreement:
            raise HTTPException(
                422,
                "Cross-model disagreement is shown in Patient Native space to preserve exact native voxel alignment.",
            )
        reg_result = _require_verified_atlas(job["batch_id"])
        source = nib.load(reg_result["paths"]["warped_t1"])
        mask_path = _ensure_template_prediction_path(job_id, reg_result)
    else:
        source = nib.load(job["paths"]["t1c"])
        mask_path = OUTPUT / job_id / "prediction.nii.gz"

    if not 0 <= index < source.shape[axis]:
        raise HTTPException(422, "Slice index is outside the source grid.")

    selection = [slice(None)] * 3
    selection[axis] = index
    selection = tuple(selection)
    plane = np.rot90(np.asarray(source.dataobj[selection], dtype=np.float32))
    foreground = plane[plane != 0]
    low, high = np.percentile(foreground, (1, 99)) if foreground.size else (0.0, 1.0)
    gray = np.clip((plane - low) / max(high - low, 1e-6), 0, 1) * 255
    gray[plane == 0] = 0
    pixels = np.repeat(gray[..., None], 3, axis=2)
    if gradcam_class is not None:
        _check_gradcam_request(job, gradcam_class)
        with lock:
            gc_entry = jobs[job_id].get("gradcam", {}).get(gradcam_class)
        if not gc_entry or gc_entry.get("state") != "completed":
            raise HTTPException(409, "Generate Grad-CAM for this class before requesting its overlay.")
        if gc_entry.get("result", {}).get("status") == "ok":
            hm_path = OUTPUT / job_id / f"gradcam_cls{gradcam_class}.nii.gz"
            hm_slice = np.rot90(np.asarray(nib.load(hm_path).dataobj[selection], dtype=np.float32))
            hm_slice = np.clip(np.nan_to_num(hm_slice, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0)
            active = hm_slice >= 0.05
            if active.any():
                heat_rgb = _gradcam_colormap_rgb(hm_slice)
                alpha = (hm_slice * opacity)[..., None]
                pixels[active] = pixels[active] * (1.0 - alpha[active]) + heat_rgb[active] * alpha[active]
    elif disagreement:
        peers = completed_predictions(job["batch_id"])
        if len(peers) < 2:
            raise HTTPException(409, "At least two predictions must finish.")
        labels = np.asarray(nib.load(mask_path).dataobj[selection])
        difference = np.zeros(labels.shape, dtype=bool)
        for peer, _ in peers:
            if peer != job_id:
                other = np.asarray(nib.load(OUTPUT / peer / "prediction.nii.gz").dataobj[selection])
                difference |= labels != other
        region = np.rot90(difference)
        pixels[region] = pixels[region] * (1 - opacity) + np.array([244, 114, 182]) * opacity
    elif overlay:
        mask = nib.load(mask_path)
        labels = np.rot90(np.rint(np.asarray(mask.dataobj[selection])).astype(np.int16))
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
def surfaces(job_id: str, space: str = "patient"):
    from services.mesh_extractor import extract_class_mesh, extract_patient_brain_shell_mesh

    job = get_job(job_id, completed=True)
    if space not in VALID_VIEW_SPACES:
        raise HTTPException(422, "space must be 'patient' or 'template'.")

    if space == "template":
        from src.cranovision.atlas.registration_v2 import resolve_template_and_atlas_paths_v2

        reg_result = _require_verified_atlas(job["batch_id"])
        pred_path = _ensure_template_prediction_path(job_id, reg_result)
        prediction = nib.load(pred_path)
        labels = np.rint(np.asarray(prediction.dataobj)).astype(np.int16)
        tpl_t1 = resolve_template_and_atlas_paths_v2(template_dir=ATLAS_TEMPLATE_DIR)["mni6_t1_las"]
        tpl_key = str(tpl_t1)
        brain = _mni6_brain_shell_cache.get(tpl_key)
        if brain is None:
            brain, _ = extract_patient_brain_shell_mesh(tpl_t1)
            _mni6_brain_shell_cache[tpl_key] = brain
    else:
        prediction = nib.load(OUTPUT / job_id / "prediction.nii.gz")
        labels = np.asarray(prediction.dataobj)
        brain, _ = extract_patient_brain_shell_mesh(job["paths"]["t1c"])

    meshes = [
        (brain, "Brain outline", "#a8bad5", 0.13),
        *[
            (extract_class_mesh(labels, entry["value"], prediction.affine), entry["code"], entry["color"], 0.85)
            for entry in job["result"]["classes"]
            if entry["volume_ml"] > 0 and np.any(labels == entry["value"])
        ],
    ]
    return [
        {"name": name, "color": color, "opacity": opacity, "bounds": mesh.bounds.tolist(),
         "vertices": mesh.vertices.T.tolist(), "faces": mesh.faces.T.tolist()}
        for mesh, name, color, opacity in meshes if mesh is not None
    ]
