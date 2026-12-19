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
    combined = "\n".join(chunks)
    tokens = re.findall(r"\(([^()]*)\)", combined)
    return " ".join(tokens) + "\n" + combined


def test_dashboard_comparison_upload_reports_and_locked_case(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "backend"))
    dashboard = importlib.import_module("backend.api.prototype")
    monkeypatch.setattr(dashboard, "OUTPUT", tmp_path)
    monkeypatch.setattr(dashboard, "jobs", {})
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
            "mL",
            "mm",
            "NETC + ET",
            "NETC + SNFH + ET",
            "Both empty",
            "1.000",
            "Cross-Model Agreement",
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

        single = client.post("/upload", data={"model": "attention_unet"}, files=volumes("Single")).json()
        run_id = single["id"]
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
