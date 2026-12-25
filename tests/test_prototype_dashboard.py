"""Regression coverage for the case-wide comparison and its reference isolation."""
import base64
import importlib
import re
import zlib
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient


def _extract_pdf_stream_text(pdf_bytes: bytes) -> str:
    """Decode ReportLab ASCII85+Flate or Flate PDF streams to inspect rendered text."""
    chunks = []
    for match in re.finditer(rb"stream\r?\n(.*?)endstream", pdf_bytes, flags=re.DOTALL):
        raw = match.group(1).strip()
        for candidate in (raw,):
            decoded = None
            try:
                decoded = zlib.decompress(base64.a85decode(candidate, adobe=True))
            except Exception:
                try:
                    decoded = zlib.decompress(candidate)
                except Exception:
                    decoded = candidate
            chunks.append(decoded.decode("latin-1", errors="ignore"))
    # Collapse ReportLab PDF string operators: (text) Tj / [(te) -10 (xt)] TJ
    # Unescape ReportLab escaped parentheses before token matching
    combined = "\n".join(chunks)
    unescaped = combined.replace("\\(", "(").replace("\\)", ")")
    tokens = re.findall(r"\(([^()]*)\)", combined)
    return " ".join(tokens) + "\n" + unescaped


def test_dashboard_comparison_upload_reports_and_locked_case(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "backend"))
    dashboard = importlib.import_module("backend.api.prototype")
    monkeypatch.setattr(dashboard, "OUTPUT", tmp_path)
    monkeypatch.setattr(dashboard, "jobs", {})
    monkeypatch.setattr(dashboard, "run_atlas", {})
    monkeypatch.setattr(dashboard, "available", lambda _: True)
    monkeypatch.setattr(dashboard, "worker", SimpleNamespace(submit=lambda execute, *args: execute(*args)))

    mri = np.zeros((12, 12, 12), dtype=np.float32)
    mri[1:11, 1:11, 1:11] = 1
    reference = np.zeros(mri.shape, dtype=np.uint8)
    reference[3:8, 3:8, 3:8] = 3
    used_inputs = []

    def fixture_predict(model, paths, case_id, output):
        assert set(paths) == set(dashboard.MODALITY_ORDER_V2)
        used_inputs.append(paths.copy())
        mask = reference.copy()
        if model == "nnunet":
            mask[3, 3, 3] = 4
        nib.save(nib.Nifti1Image(mask, np.eye(4)), output)
        return {
            "shape": list(mask.shape), "orientation": ["R", "A", "S"],
            "device": "cpu", "checkpoint_sha256": "b" * 64,
            "classes": [
                {"value": 3, "code": "ET", "name": "Enhancing Tissue", "color": "#FF3B30", "volume_ml": 0.125},
            ],
        }

    monkeypatch.setattr(dashboard, "predict", fixture_predict)
    app = FastAPI()
    app.include_router(dashboard.router)
    form = {"model": "attention_unet", "additional_models": ["nnunet", "swin_unetr", "nnunet"]}

    def volumes(case_id):
        images = dict.fromkeys(dashboard.MODALITY_ORDER_V2, mri)
        images["seg"] = reference
        return [
            ("files", (f"{case_id}-{suffix}.nii", nib.Nifti1Image(data, np.eye(4)).to_bytes()))
            for suffix, data in images.items()
        ]

    with TestClient(app) as client:
        locked_case = dashboard.FOLD["test_cases"][0]
        assert client.post("/upload", data=form, files=volumes(locked_case)).status_code == 403
        assert client.post(f"/demo-cases/{locked_case}", data=form).status_code == 404
        response = client.post("/upload", data=form, files=volumes("Fixture"))
        assert response.status_code == 202
        batch = response.json()
        assert [item["model"] for item in batch["jobs"]] == ["attention_unet", "nnunet", "swin_unetr"]
        assert len(used_inputs) == 3
        assert used_inputs[0] == used_inputs[1] == used_inputs[2]
        chosen = batch["id"]
        result = client.get(f"/jobs/{chosen}").json()["result"]
        assert result["macro4_dice"] == 1
        assert result["reference_dice"]["ET"] == 1
        assert result["reference_regions"]["ET"] == {"hd95_mm": 0.0, "pred_present": True, "ref_present": True}
        assert result["reference_regions"]["NETC"] == {"hd95_mm": None, "pred_present": False, "ref_present": False}
        guide = client.get("/measurement-guide").json()
        assert set(guide["regions"]) == set(result["reference_dice"])
        assert guide["regions"]["RC"][0] == "Resection cavity"
        assert "surgically removed" in guide["regions"]["RC"][1].lower()
        assert any("1.000" in text for text in guide["terms"].values())

        report = client.get(f"/jobs/{chosen}/report")
        assert report.headers["content-type"] == "application/pdf"
        assert report.headers["content-disposition"].startswith("attachment;")
        assert report.content.startswith(b"%PDF-")
        pdf_text = _extract_pdf_stream_text(report.content)
        for expected in (
            "RESEARCH USE ONLY",
            "Fixture",
            "Attention U-Net",
            "nnU-Net v2",
            "SwinUNETR",
            "mL",
            "mm",
            "NETC + ET",
            "NETC + SNFH + ET",
            "Both empty",
            "1.000",
            "Cross-Model Comparison & Agreement",
            "b" * 16,
        ):
            assert expected in pdf_text, f"Missing {expected!r} in generated research PDF"
        reference_pages = [
            _extract_pdf_stream_text(stream.group(0))
            for stream in re.finditer(rb"stream\r?\n.*?endstream", report.content, re.DOTALL)
        ]
        sections = [page for page in reference_pages if "Comparison with Reference Annotation" in page]
        assert len(sections) == 1
        assert "Macro-4 All-State Dice" in sections[0]
        assert "Both empty" in sections[0]

        inline_report = client.get(f"/jobs/{chosen}/report", params={"inline": True})
        assert inline_report.headers["content-type"] == "application/pdf"
        assert inline_report.headers["content-disposition"].startswith("inline;")

        nnunet_id = next(item["id"] for item in batch["jobs"] if item["model"] == "nnunet")
        nnunet_pdf_text = _extract_pdf_stream_text(client.get(f"/jobs/{nnunet_id}/report").content)
        assert "nnU-Net v2" in nnunet_pdf_text
        assert "Reference empty" in nnunet_pdf_text
        prediction = client.get(f"/jobs/{chosen}/prediction")
        assert prediction.content.startswith(b"\x1f\x8b")
        image = client.get(f"/jobs/{chosen}/slice", params={"axis": 2, "index": 4, "opacity": 0.5})
        assert image.headers["content-type"] == "image/png"
        surfaces = client.get(f"/jobs/{chosen}/surfaces").json()
        tumor = next(mesh for mesh in surfaces if mesh["name"] == "ET")
        assert np.shape(tumor["bounds"]) == (2, 3)
        agreement = client.get(f"/jobs/{chosen}/agreement").json()
        assert agreement == [
            {"model": "nnunet", "foreground_agreement": 124 / 125},
            {"model": "swin_unetr", "foreground_agreement": 1},
        ]
        aggregate = client.get(f"/runs/{chosen}/agreement").json()
        assert aggregate["model_count"] == 3
        assert aggregate["foreground_agreement"] == 124 / 125
        assert aggregate["whole_volume_agreement"] == 1 - 1 / mri.size
        differences = client.get(f"/jobs/{chosen}/slice", params={"axis": 2, "index": 3, "disagreement": True})
        assert differences.headers["content-type"] == "image/png"
        assert differences.content != client.get(
            f"/jobs/{chosen}/slice", params={"axis": 2, "index": 3, "overlay": False},
        ).content

        # Unified case-level report on /runs/{run_id}/report covers all 3 models without triggering inference
        n_calls_before = len(used_inputs)
        run_report = client.get(f"/runs/{chosen}/report")
        assert run_report.status_code == 200
        assert run_report.headers["content-type"] == "application/pdf"
        assert run_report.content.startswith(b"%PDF-")
        assert len(used_inputs) == n_calls_before
        run_pdf_text = _extract_pdf_stream_text(run_report.content)
        assert "Complete 3-Model Report" in run_pdf_text
        assert "Attention U-Net" in run_pdf_text
        assert "nnU-Net v2" in run_pdf_text
        assert "SwinUNETR" in run_pdf_text

        single = client.post("/upload", data={"model": "attention_unet"}, files=volumes("Single")).json()
        run_id = single["id"]
        # Partial run PDF explicitly labels 1/3 coverage and does not launch missing models
        partial_pdf = client.get(f"/runs/{run_id}/report")
        assert partial_pdf.status_code == 200
        partial_text = _extract_pdf_stream_text(partial_pdf.content)
        assert "Partial Run Report" in partial_text
        assert "1/3" in partial_text
        extra = client.post(f"/runs/{run_id}/models/nnunet")
        assert extra.status_code == 202
        next_job = extra.json()
        assert next_job["id"] != run_id
        assert client.post(f"/runs/{run_id}/models/nnunet").json() == next_job
        assert client.get(f"/runs/{run_id}").json()["jobs"] == [single["jobs"][0], next_job]
        assert used_inputs[-1] == used_inputs[-2]
        first_result = client.get(f"/jobs/{run_id}").json()["result"]
        second_result = client.get(f"/jobs/{next_job['id']}").json()["result"]
        assert first_result["reference_dice"]["ET"] != second_result["reference_dice"]["ET"]
        assert client.get(f"/jobs/{run_id}/prediction").content != client.get(
            f"/jobs/{next_job['id']}/prediction"
        ).content


def test_dashboard_opt_in_gradcam_model_gating_isolation_and_absent_suppression(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "backend"))
    dashboard = importlib.import_module("backend.api.prototype")
    monkeypatch.setattr(dashboard, "OUTPUT", tmp_path)
    monkeypatch.setattr(dashboard, "jobs", {})
    monkeypatch.setattr(dashboard, "run_atlas", {})
    monkeypatch.setattr(dashboard, "available", lambda _: True)
    monkeypatch.setattr(dashboard, "worker", SimpleNamespace(submit=lambda fn, *args: fn(*args)))

    mri = np.zeros((12, 12, 12), dtype=np.float32)
    mri[1:11, 1:11, 1:11] = 1.0
    reference = np.zeros(mri.shape, dtype=np.uint8)
    reference[3:8, 3:8, 3:8] = 3

    def fixture_predict(model, paths, case_id, output):
        nib.save(nib.Nifti1Image(reference.copy(), np.eye(4)), output)
        return {
            "shape": list(reference.shape), "orientation": ["R", "A", "S"],
            "device": "cpu", "checkpoint_sha256": "a" * 64,
            "classes": [
                {"value": 1, "code": "NETC", "name": "Non-Enhancing Tumor Core", "color": "#00E5FF", "volume_ml": 0.0},
                {"value": 2, "code": "SNFH", "name": "Surrounding FLAIR Hyperintensity", "color": "#FFD700", "volume_ml": 0.0},
                {"value": 3, "code": "ET", "name": "Enhancing Tissue", "color": "#FF3B30", "volume_ml": 0.125},
                {"value": 4, "code": "RC", "name": "Resection Cavity", "color": "#A855F7", "volume_ml": 0.0},
            ],
        }

    def fixture_model_gradcam(model_id, paths, prediction_path, case_id, target_class, output):
        layer = "model.1.merge" if model_id == "attention_unet" else "decoder.stages.4"
        if target_class == 3:
            hm = np.zeros(mri.shape, dtype=np.float32)
            hm[4:7, 4:7, 4:7] = 0.9 if model_id == "attention_unet" else 0.7
            nib.save(nib.Nifti1Image(hm, np.eye(4)), output)
            return {
                "model": model_id, "checkpoint_sha256": "a" * 64,
                "target_layer": layer, "target_class": 3, "target_class_code": "ET",
                "target_class_name": "Enhancing Tissue", "status": "ok",
                "status_reason": "Valid finite [0, 1] Grad-CAM heatmap.",
                "n_support_voxels": 125, "n_active_windows": 1, "raw_max": 0.42,
                "runtime_seconds": 0.1, "device": "cpu",
                "experimental_notice": f"Experimental {model_id} Grad-CAM ({layer}).",
            }
        status = "target_absent" if target_class == 1 else "uninformative"
        nib.save(nib.Nifti1Image(np.zeros(mri.shape, dtype=np.float32), np.eye(4)), output)
        return {
            "model": model_id, "checkpoint_sha256": "a" * 64,
            "target_layer": layer, "target_class": target_class,
            "target_class_code": "NETC" if target_class == 1 else "RC",
            "target_class_name": "Non-Enhancing Tumor Core" if target_class == 1 else "Resection Cavity",
            "status": status, "status_reason": f"Suppressed ({status}).",
            "n_support_voxels": 0, "n_active_windows": 0, "raw_max": 0.0,
            "runtime_seconds": 0.01, "device": "cpu",
            "experimental_notice": f"Experimental {model_id} Grad-CAM ({layer}).",
        }

    monkeypatch.setattr(dashboard, "predict", fixture_predict)
    monkeypatch.setattr(dashboard, "compute_model_gradcam", fixture_model_gradcam)

    app = FastAPI()
    app.include_router(dashboard.router)
    files = [
        ("files", (f"GcCase-{suffix}.nii", nib.Nifti1Image(mri, np.eye(4)).to_bytes()))
        for suffix in dashboard.MODALITY_ORDER_V2
    ]

    with TestClient(app) as client:
        inventory = {item["id"]: item for item in client.get("/models").json()}
        assert inventory["attention_unet"]["gradcam_supported"] is True
        assert inventory["attention_unet"]["gradcam_target_layer"] == "model.1.merge"
        assert inventory["nnunet"]["gradcam_supported"] is True
        assert inventory["nnunet"]["gradcam_target_layer"] == "decoder.stages.4"
        assert inventory["swin_unetr"]["gradcam_supported"] is False
        assert inventory["swin_unetr"]["gradcam_target_layer"] is None

        batch = client.post(
            "/upload",
            data={"model": "attention_unet", "additional_models": ["nnunet", "swin_unetr"]},
            files=files,
        ).json()
        att_id = next(item["id"] for item in batch["jobs"] if item["model"] == "attention_unet")
        nn_id = next(item["id"] for item in batch["jobs"] if item["model"] == "nnunet")
        swin_id = next(item["id"] for item in batch["jobs"] if item["model"] == "swin_unetr")

        # SwinUNETR Grad-CAM is strictly withheld (failed C8 CPU runtime gate) and never shared
        assert client.post(f"/jobs/{swin_id}/gradcam", params={"target_class": 3}).status_code == 422
        assert client.get(f"/jobs/{swin_id}/gradcam/3").status_code == 422
        assert client.get(f"/jobs/{swin_id}/slice", params={"axis": 2, "index": 5, "gradcam_class": 3}).status_code == 422
        # Reject invalid target classes (background 0 or out-of-range 5)
        assert client.post(f"/jobs/{att_id}/gradcam", params={"target_class": 0}).status_code == 422
        assert client.post(f"/jobs/{nn_id}/gradcam", params={"target_class": 5}).status_code == 422
        # Slice rejects ungenerated Grad-CAM with 409 and disagreement+gradcam conflict with 422
        assert client.get(f"/jobs/{att_id}/slice", params={"axis": 2, "index": 5, "gradcam_class": 3}).status_code == 409
        assert client.get(f"/jobs/{nn_id}/slice", params={"axis": 2, "index": 5, "gradcam_class": 3}).status_code == 409
        assert client.get(f"/jobs/{att_id}/slice", params={"axis": 2, "index": 5, "disagreement": True, "gradcam_class": 3}).status_code == 422

        # Idle before opt-in request on both supported models
        assert client.get(f"/jobs/{att_id}/gradcam/3").json()["state"] == "idle"
        assert client.get(f"/jobs/{nn_id}/gradcam/3").json()["state"] == "idle"

        # Generating Attention U-Net Grad-CAM does NOT populate nnU-Net's Grad-CAM (strict model isolation)
        att_res = client.post(f"/jobs/{att_id}/gradcam", params={"target_class": 3})
        assert att_res.status_code == 200
        assert att_res.json()["result"]["model"] == "attention_unet"
        assert att_res.json()["result"]["target_layer"] == "model.1.merge"
        assert client.get(f"/jobs/{nn_id}/gradcam/3").json()["state"] == "idle"

        # Opt-in nnU-Net v2 Grad-CAM runs independently with decoder.stages.4 and renders its own overlay
        nn_res = client.post(f"/jobs/{nn_id}/gradcam", params={"target_class": 3})
        assert nn_res.status_code == 200
        assert nn_res.json()["result"]["model"] == "nnunet"
        assert nn_res.json()["result"]["target_layer"] == "decoder.stages.4"

        plain_nn = client.get(f"/jobs/{nn_id}/slice", params={"axis": 2, "index": 5, "overlay": False}).content
        gc_nn = client.get(f"/jobs/{nn_id}/slice", params={"axis": 2, "index": 5, "overlay": False, "gradcam_class": 3}).content
        gc_att = client.get(f"/jobs/{att_id}/slice", params={"axis": 2, "index": 5, "overlay": False, "gradcam_class": 3}).content
        assert gc_nn != plain_nn
        assert gc_nn != gc_att

        # Absent target suppression on nnU-Net leaves slice identical to plain T1c
        nn_abs = client.post(f"/jobs/{nn_id}/gradcam", params={"target_class": 1})
        assert nn_abs.status_code == 200
        assert nn_abs.json()["result"]["status"] == "target_absent"
        assert client.get(f"/jobs/{nn_id}/slice", params={"axis": 2, "index": 5, "overlay": False, "gradcam_class": 1}).content == plain_nn
        plain_slice = client.get(f"/jobs/{att_id}/slice", params={"axis": 2, "index": 5, "overlay": False}).content

        # Present-target ET (3) succeeds and modifies slice overlay
        et_resp = client.post(f"/jobs/{att_id}/gradcam", params={"target_class": 3})
        assert et_resp.status_code == 200
        et_body = et_resp.json()
        assert et_body["state"] == "completed"
        assert et_body["result"]["status"] == "ok"
        assert et_body["result"]["target_layer"] == "model.1.merge"
        et_slice = client.get(f"/jobs/{att_id}/slice", params={"axis": 2, "index": 5, "overlay": False, "gradcam_class": 3})
        assert et_slice.headers["content-type"] == "image/png"
        assert et_slice.content != plain_slice

        # Absent-target NETC (1) and uninformative RC (4) suppress heatmap overlay cleanly
        for cls_id, expected_status in ((1, "target_absent"), (4, "uninformative")):
            resp = client.post(f"/jobs/{att_id}/gradcam", params={"target_class": cls_id})
            assert resp.status_code == 200
            assert resp.json()["result"]["status"] == expected_status
            suppressed = client.get(f"/jobs/{att_id}/slice", params={"axis": 2, "index": 5, "overlay": False, "gradcam_class": cls_id})
            assert suppressed.status_code == 200
            assert suppressed.content == plain_slice

            # 3D Grad-CAM surfaces must also suppress cleanly (surfaces == [])
            s3d = client.get(f"/jobs/{att_id}/gradcam/{cls_id}/surfaces", params={"threshold": 0.35})
            assert s3d.status_code == 200
            assert s3d.json()["status"] == expected_status
            assert s3d.json()["surfaces"] == []

        # 3D Grad-CAM surfaces succeed for present ET on both Attention U-Net and nnU-Net
        att_3d = client.get(f"/jobs/{att_id}/gradcam/3/surfaces", params={"threshold": 0.35})
        assert att_3d.status_code == 200
        att_3d_body = att_3d.json()
        assert att_3d_body["status"] == "ok"
        assert att_3d_body["model"] == "attention_unet"
        assert att_3d_body["target_layer"] == "model.1.merge"
        assert len(att_3d_body["surfaces"]) >= 1
        assert att_3d_body["peak_world_mm"] is not None

        nn_3d = client.get(f"/jobs/{nn_id}/gradcam/3/surfaces", params={"threshold": 0.35})
        assert nn_3d.status_code == 200
        assert nn_3d.json()["model"] == "nnunet"
        assert nn_3d.json()["target_layer"] == "decoder.stages.4"
        assert len(nn_3d.json()["surfaces"]) >= 1

        # SwinUNETR 3D Grad-CAM is blocked with 422; invalid threshold is 422; ungenerated class is 409
        assert client.get(f"/jobs/{swin_id}/gradcam/3/surfaces").status_code == 422
        assert client.get(f"/jobs/{att_id}/gradcam/3/surfaces", params={"threshold": 0.99}).status_code == 422
        assert client.get(f"/jobs/{att_id}/gradcam/2/surfaces").status_code == 409


def test_dashboard_opt_in_atlas_qc_gate_template_space_and_suppression(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "backend"))
    dashboard = importlib.import_module("backend.api.prototype")
    import src.cranovision.atlas.registration_v2 as reg_v2

    monkeypatch.setattr(dashboard, "OUTPUT", tmp_path)
    monkeypatch.setattr(dashboard, "jobs", {})
    monkeypatch.setattr(dashboard, "run_atlas", {})
    monkeypatch.setattr(dashboard, "available", lambda _: True)
    monkeypatch.setattr(dashboard, "worker", SimpleNamespace(submit=lambda fn, *args: fn(*args)))

    mri = np.zeros((16, 16, 16), dtype=np.float32)
    mri[2:14, 2:14, 2:14] = 1.0
    mask = np.zeros(mri.shape, dtype=np.uint8)
    mask[5:11, 5:11, 5:11] = 3
    warped_t1 = tmp_path / "warped_t1.nii.gz"
    warped_mask = tmp_path / "warped_mask.nii.gz"
    nib.save(nib.Nifti1Image(mri, np.eye(4)), warped_t1)
    nib.save(nib.Nifti1Image(mask, np.eye(4)), warped_mask)

    def fixture_predict(model, paths, case_id, output):
        nib.save(nib.Nifti1Image(mask.copy(), np.eye(4)), output)
        return {
            "shape": list(mask.shape), "orientation": ["R", "A", "S"],
            "device": "cpu", "checkpoint_sha256": "c" * 64,
            "classes": [
                {"value": 1, "code": "NETC", "name": "Non-Enhancing Tumor Core", "color": "#00E5FF", "volume_ml": 0.0},
                {"value": 2, "code": "SNFH", "name": "Surrounding FLAIR Hyperintensity", "color": "#FFD700", "volume_ml": 0.0},
                {"value": 3, "code": "ET", "name": "Enhancing Tissue", "color": "#FF3B30", "volume_ml": 0.216},
                {"value": 4, "code": "RC", "name": "Resection Cavity", "color": "#A855F7", "volume_ml": 0.0},
            ],
        }

    qc_flag = {"passed": True}

    def fixture_register(case_id, t1_path, lesion_mask_path=None, **kwargs):
        return {
            "case_id": case_id,
            "method": "syn_masked",
            "from_cache": False,
            "paths": {
                "warped_t1": str(warped_t1),
                "warped_mask_5class": str(warped_mask),
                "fwd_transforms": [],
                "inv_transforms": [],
                "inv_whichtoinvert": [],
                "ho_cortical_in_patient_native": str(warped_mask),
                "ho_subcortical_in_patient_native": str(warped_mask),
            },
            "qc": {
                "qc_passed": qc_flag["passed"],
                "status": "passed" if qc_flag["passed"] else "failed",
                "suppress_atlas_interpretation": not qc_flag["passed"],
                "failure_reasons": [] if qc_flag["passed"] else ["Healthy NCC below 0.55"],
                "metrics": {
                    "whole_brain_dice": 0.972,
                    "healthy_brain_dice": 0.970,
                    "healthy_ncc": 0.761 if qc_flag["passed"] else 0.31,
                    "brain_centroid_shift_mm": 0.28,
                    "lr_hemisphere_agreement_pct": 100.0,
                    "jacobian": {"pct_nonpositive_healthy": 0.0, "min_det_j_healthy": 0.21},
                },
            },
            "metadata": {
                "elapsed_seconds": 0.2,
                "template_and_atlas_provenance": {
                    "template_edition": "MNI152NLin6Asym (1 mm LAS)",
                    "atlas_edition": "FSL Harvard-Oxford maxprob-thr25-1mm",
                    "atlas_probability_threshold_pct": 25,
                    "atlas_license": "FSL Academic / Non-Commercial License",
                    "exploratory_disclaimer": "Exploratory anatomical context only.",
                    "canonical_grid": {"shape": [16, 16, 16], "axcodes": "RAS"},
                },
            },
        }

    def fixture_atlas_context(*, native_mask_path, registration_result, top_n_regions=6):
        passed = bool(registration_result["qc"]["qc_passed"])
        if not passed:
            return {
                "case_id": registration_result["case_id"],
                "atlas_available": False,
                "status": "suppressed_qc_failed",
                "qc_passed": False,
                "suppression_reasons": registration_result["qc"]["failure_reasons"],
                "compartments": {},
            }
        return {
            "case_id": registration_result["case_id"],
            "atlas_available": True,
            "status": "available_exploratory",
            "qc_passed": True,
            "atlas_edition": "FSL Harvard-Oxford maxprob-thr25-1mm",
            "template_edition": "MNI152NLin6Asym (1 mm LAS)",
            "probability_threshold_pct": 25,
            "atlas_license": "FSL Academic / Non-Commercial License",
            "disclaimer": "Exploratory anatomical context only.",
            "suppression_reasons": [],
            "compartments": {
                "ET": {
                    "present": True,
                    "native_voxels": 216,
                    "native_volume_ml": 0.216,
                    "hemisphere": {"left_pct": 100.0, "right_pct": 0.0, "midline_pct": 0.0, "lateralization": "left"},
                    "top_cortical_regions": [
                        {"label_id": 1, "region_name": "Frontal Pole", "lobe": "Frontal Lobe", "voxels": 180, "pct_of_compartment": 83.3},
                    ],
                    "top_subcortical_regions": [],
                    "unlabeled_atlas_pct": 16.7,
                }
            },
        }

    monkeypatch.setattr(dashboard, "predict", fixture_predict)
    monkeypatch.setattr(reg_v2, "register_patient_to_mni_v2", fixture_register)
    monkeypatch.setattr(reg_v2, "compute_exploratory_atlas_context_v2", fixture_atlas_context)
    monkeypatch.setattr(dashboard, "_ensure_template_prediction_path", lambda jid, reg: warped_mask)
    monkeypatch.setattr(reg_v2, "resolve_template_and_atlas_paths_v2", lambda template_dir=None: {"mni6_t1_las": warped_t1})

    app = FastAPI()
    app.include_router(dashboard.router)
    files = [
        ("files", (f"AtlasCase-{suffix}.nii", nib.Nifti1Image(mri, np.eye(4)).to_bytes()))
        for suffix in dashboard.MODALITY_ORDER_V2
    ]

    with TestClient(app) as client:
        batch = client.post("/upload", data={"model": "nnunet"}, files=files).json()
        run_id = batch["id"]
        job_id = batch["jobs"][0]["id"]

        # Idle before opt-in registration; template slices & atlas-context return 409
        assert client.get(f"/runs/{run_id}/atlas").json()["state"] == "idle"
        assert client.get(f"/jobs/{job_id}/atlas-context").status_code == 409
        assert client.get(f"/jobs/{job_id}/slice", params={"axis": 2, "index": 8, "space": "template"}).status_code == 409

        # Template + Grad-CAM and Template + Disagreement are rejected with 422
        assert client.get(f"/jobs/{job_id}/slice", params={"axis": 2, "index": 8, "space": "template", "gradcam_class": 3}).status_code == 422
        assert client.get(f"/jobs/{job_id}/slice", params={"axis": 2, "index": 8, "space": "template", "disagreement": True}).status_code == 422

        # Trigger verified opt-in registration
        reg_resp = client.post(f"/runs/{run_id}/atlas")
        assert reg_resp.status_code == 200
        assert reg_resp.json()["qc_passed"] is True

        # Template slice, template 3D surfaces, and exploratory atlas context all succeed
        tpl_slice = client.get(f"/jobs/{job_id}/slice", params={"axis": 2, "index": 8, "space": "template"})
        assert tpl_slice.status_code == 200
        assert tpl_slice.headers["content-type"] == "image/png"
        tpl_surf = client.get(f"/jobs/{job_id}/surfaces", params={"space": "template"})
        assert tpl_surf.status_code == 200
        assert any(mesh["name"] == "ET" for mesh in tpl_surf.json())
        ctx = client.get(f"/jobs/{job_id}/atlas-context")
        assert ctx.status_code == 200
        assert ctx.json()["atlas_available"] is True
        assert ctx.json()["compartments"]["ET"]["top_cortical_regions"][0]["region_name"] == "Frontal Pole"

        # Case PDF now includes verified Section 7 atlas context including Jacobian QC
        pdf_with_atlas = _extract_pdf_stream_text(client.get(f"/runs/{run_id}/report").content)
        assert "MNI152NLin6Asym" in pdf_with_atlas
        assert "Frontal Pole" in pdf_with_atlas
        assert "Non-pos det(J): 0.000%" in pdf_with_atlas

        # QC-failed run suppresses template views (409) and suppresses atlas context (atlas_available=False)
        qc_flag["passed"] = False
        batch_fail = client.post("/upload", data={"model": "nnunet"}, files=files).json()
        fail_run = batch_fail["id"]
        fail_job = batch_fail["jobs"][0]["id"]
        fail_reg = client.post(f"/runs/{fail_run}/atlas")
        assert fail_reg.status_code == 200
        assert fail_reg.json()["qc_passed"] is False
        assert client.get(f"/jobs/{fail_job}/slice", params={"axis": 2, "index": 8, "space": "template"}).status_code == 409
        assert client.get(f"/jobs/{fail_job}/surfaces", params={"space": "template"}).status_code == 409
        fail_ctx = client.get(f"/jobs/{fail_job}/atlas-context")
        assert fail_ctx.status_code == 200
        assert fail_ctx.json()["atlas_available"] is False
        assert fail_ctx.json()["status"] == "suppressed_qc_failed"
