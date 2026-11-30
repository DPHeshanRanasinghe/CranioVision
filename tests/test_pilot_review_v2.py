"""
CranioVision Milestone 3B — Focused Regression Tests for Pilot Review Module
and Milestone 3A Post-Training Visualization Branch.

Covers:
  1. Read-only checkpoint & download-verification integrity checks + tamper detection.
  2. Strict outer-test lock enforcement (partition='test' refused unconditionally).
  3. Inference-only inner-validation reproduction, discrepancy comparison, weakness
     analysis, deterministic overlay selection, and review plot rendering on a
     small synthetic fixture.
  4. Direct execution of the Milestone 3A notebook's post-training visualization
     cell (Cell 8) on a small synthetic fixture — closing the RUN_TRAINING=False
     coverage gap and regression-testing Codex's ``import numpy as np`` fix.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

import nibabel as nib
import numpy as np
import pytest
import torch

from src.cranovision.data.labels_v2 import LABEL_SCHEMA_VERSION
from src.cranovision.data.loaders_v2 import PatchSamplingConfigV2
from src.cranovision.data.preprocessing_v2 import PreprocessConfigV2
from src.cranovision.training.checkpoints_v2 import save_checkpoint_v2
from src.cranovision.training.pilot_review_v2 import (
    analyze_pilot_weaknesses_v2,
    audit_all_four_zero_predictions_v2,
    compare_reproduced_vs_saved_v2,
    inspect_checkpoint_batchnorm_and_zero_probe_v2,
    plot_all_vs_present_dice_v2,
    plot_failure_diagnostics_v2,
    plot_patient_level_review_v2,
    plot_review_learning_curves_v2,
    plot_review_triplanar_overlay_v2,
    plot_zero_background_diagnostic_v2,
    reproduce_inner_validation_review_v2,
    select_review_overlay_cases_v2,
    trace_zero_background_pipeline_v2,
    verify_original_artifacts_unmodified_v2,
    verify_recovered_pilot_artifacts_v2,
)
from src.cranovision.inference.sliding_window_v2 import SlidingWindowConfigV2
from src.cranovision.training.pilot_train_v2 import Fold0PilotConfigV2, evaluate_inner_validation_v2
from src.cranovision.training.smoke_test_v2 import (
    ATTENTION_UNET_PRESETS_V2,
    build_attention_unet_v2,
    count_model_parameters_v2,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
M3A_NOTEBOOK_PATH = REPO_ROOT / "research" / "training" / "milestone3a_fold0_pilot_colab_kaggle.ipynb"


def _write_synthetic_case(
    root: Path,
    case_id: str,
    *,
    shape: tuple[int, int, int] = (32, 32, 32),
    seed: int = 0,
    include_netc: bool = True,
    include_et: bool = True,
    include_rc: bool = True,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    cdir = root / case_id
    cdir.mkdir(parents=True, exist_ok=True)
    affine = np.diag([-1.0, 1.0, 1.0, 1.0])  # LAS 1mm

    # Create synthetic brain sphere
    gx, gy, gz = np.ogrid[: shape[0], : shape[1], : shape[2]]
    cx, cy, cz = shape[0] // 2, shape[1] // 2, shape[2] // 2
    brain = ((gx - cx) ** 2 + (gy - cy) ** 2 + (gz - cz) ** 2) <= (min(shape) // 2 - 2) ** 2

    for mod in ("t1n", "t1c", "t2w", "t2f"):
        vol = np.zeros(shape, dtype=np.float32)
        vol[brain] = rng.normal(loc=100.0, scale=15.0, size=int(brain.sum())).astype(np.float32)
        nib.save(nib.Nifti1Image(vol, affine), str(cdir / f"{case_id}-{mod}.nii"))

    seg = np.zeros(shape, dtype=np.uint8)
    seg[cx - 5 : cx + 5, cy - 5 : cy + 5, cz - 5 : cz + 5] = 2  # SNFH always present
    if include_netc:
        seg[cx - 2 : cx, cy - 2 : cy, cz - 2 : cz] = 1
    if include_et:
        seg[cx : cx + 3, cy : cy + 3, cz : cz + 3] = 3
    if include_rc:
        seg[cx - 4 : cx - 2, cy + 2 : cy + 4, cz - 2 : cz + 1] = 4
    nib.save(nib.Nifti1Image(seg, affine), str(cdir / f"{case_id}-seg.nii"))

    return {
        "case_id": case_id,
        "patient_id": case_id.rsplit("-", 1)[0],
        "fold": 0,
        "partition": "val",
        "image": [
            str(cdir / f"{case_id}-t1n.nii"),
            str(cdir / f"{case_id}-t1c.nii"),
            str(cdir / f"{case_id}-t2w.nii"),
            str(cdir / f"{case_id}-t2f.nii"),
        ],
        "label": str(cdir / f"{case_id}-seg.nii"),
    }


def _sha256_bytes(path: Path) -> tuple[int, str]:
    b = path.read_bytes()
    return len(b), hashlib.sha256(b).hexdigest()


def _make_synthetic_recovered_run(tmp_path: Path) -> Dict[str, Any]:
    """Create a minimal synthetic recovered run (smoke_reduced, 32^3) + 4 val cases."""
    data_dir = tmp_path / "data"
    run_dir = tmp_path / "recovered" / "m3a_fold0_pilot"
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    cases = [
        _write_synthetic_case(data_dir, "BraTS-SYN-0001-101", seed=1, include_netc=True, include_et=True, include_rc=True),
        _write_synthetic_case(data_dir, "BraTS-SYN-0001-102", seed=2, include_netc=True, include_et=False, include_rc=True),
        _write_synthetic_case(data_dir, "BraTS-SYN-0002-101", seed=3, include_netc=False, include_et=True, include_rc=False),
        _write_synthetic_case(data_dir, "BraTS-SYN-0002-102", seed=4, include_netc=False, include_et=False, include_rc=False),
    ]

    pp_cfg = PreprocessConfigV2(pad_divisor=16, min_spatial_size=(32, 32, 32))
    pilot_cfg = Fold0PilotConfigV2(
        model_preset="smoke_reduced",
        patch_size=(32, 32, 32),
        sw_roi_size=(32, 32, 32),
        sw_overlap=0.25,
        max_epochs=2,
        use_amp=False,
        seed=1234,
        val_n_bootstrap=25,
        preprocess_config=pp_cfg,
        sampling_config=PatchSamplingConfigV2(patch_size=(32, 32, 32)),
    )
    model = build_attention_unet_v2(ATTENTION_UNET_PRESETS_V2["smoke_reduced"], seed=1234)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    param_stats = count_model_parameters_v2(model)

    # Load actual approved manifest so manifest_id/SHA-256 verification uses real format
    manifest_path = REPO_ROOT / "data" / "splits" / "brats_gli_2024_5fold_patient_grouped_v1.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cfg_dict = pilot_cfg.to_dict()

    history = [
        {
            "epoch": 0,
            "lr": 1e-4,
            "train_loss": 2.1,
            "train_dice_loss": 0.95,
            "train_ce_loss": 1.15,
            "val_selection_score": 0.20,
            "val_per_region_patient_avg_dice_all": {
                "ET": 0.15, "TC": 0.15, "WT": 0.30, "RC": 0.20, "NETC": 0.10, "SNFH": 0.28
            },
        },
        {
            "epoch": 1,
            "lr": 5e-5,
            "train_loss": 1.8,
            "train_dice_loss": 0.92,
            "train_ce_loss": 0.88,
            "val_selection_score": 0.25,
            "val_per_region_patient_avg_dice_all": {
                "ET": 0.20, "TC": 0.20, "WT": 0.35, "RC": 0.25, "NETC": 0.15, "SNFH": 0.33
            },
        },
    ]

    for ck_name in ("best.pt", "last.pt"):
        save_checkpoint_v2(
            run_dir / "checkpoints" / ck_name,
            model=model,
            optimizer=optimizer,
            step=20,
            epoch=1,
            seed=1234,
            manifest_id=manifest["manifest_id"],
            manifest_structure_sha256=manifest["manifest_structure_sha256"],
            config=cfg_dict,
            git_commit="deadbeef" * 5,
            extra={"best_epoch": 1, "best_selection_score": 0.25, "history": history},
        )

    best_loaded = torch.load(run_dir / "checkpoints" / "best.pt", map_location="cpu", weights_only=False)
    code_prov = dict(best_loaded["code_provenance"])
    code_prov["git_commit"] = "deadbeef" * 5
    code_prov["git_is_dirty"] = False

    run_meta = {
        "pilot_version": "cranovision_fold0_pilot_v2.0.0",
        "outer_test_locked": True,
        "code_provenance": code_prov,
        "manifest_id": manifest["manifest_id"],
        "manifest_structure_sha256": manifest["manifest_structure_sha256"],
        "model_parameters": param_stats,
        "config": cfg_dict,
        "epochs_completed": 2,
        "global_step": 20,
        "best_epoch": 1,
        "best_selection_score": 0.25,
    }
    (run_dir / "run_metadata.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")
    (run_dir / "epoch_history.json").write_text(json.dumps({"history": history}, indent=2), encoding="utf-8")

    # Run reproduction once to create a consistent saved best_val_summary.json
    repro_init = reproduce_inner_validation_review_v2(
        checkpoint_path=run_dir / "checkpoints" / "best.pt",
        run_metadata=run_meta,
        data_dir=data_dir,
        output_dir=tmp_path / "seed_out",
        device=torch.device("cpu"),
        manifest_path=manifest_path,
        save_predictions=False,
        case_dicts_override=cases,
        allow_synthetic_override=True,
    )
    run_meta["best_selection_score"] = repro_init["selection_score"]
    (run_dir / "run_metadata.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")

    best_val_summary = {
        "best_epoch": 1,
        "selection_metric_name": repro_init["selection_metric_name"],
        "selection_score": repro_init["selection_score"],
        "n_patients": repro_init["n_patients"],
        "n_scans": repro_init["n_scans"],
        "primary_macro_4": repro_init["primary_macro_4"],
        "per_region_summary": repro_init["per_region_summary"],
        "patient_rows": repro_init["patient_rows"],
        "case_scores": repro_init["case_scores"],
    }
    (run_dir / "best_val_summary.json").write_text(json.dumps(best_val_summary, indent=2), encoding="utf-8")

    dv_files = []
    for rel in (
        "best_val_summary.json",
        "checkpoints/best.pt",
        "checkpoints/last.pt",
        "epoch_history.json",
        "run_metadata.json",
    ):
        nb, sh = _sha256_bytes(run_dir / rel)
        dv_files.append({"path": rel, "bytes": nb, "sha256": sh})
    dv_path = tmp_path / "recovered" / "download_verification.json"
    dv_path.write_text(json.dumps({"source": "synthetic/test/1", "files": dv_files}, indent=2), encoding="utf-8")

    return {
        "data_dir": data_dir,
        "run_dir": run_dir,
        "dv_path": dv_path,
        "manifest_path": manifest_path,
        "cases": cases,
        "run_meta": run_meta,
        "best_val_summary": best_val_summary,
        "history": history,
        "pilot_cfg": pilot_cfg,
    }


def test_recovered_artifact_verification_and_tamper_detection(tmp_path: Path) -> None:
    fx = _make_synthetic_recovered_run(tmp_path)
    res = verify_recovered_pilot_artifacts_v2(
        recovered_run_dir=fx["run_dir"],
        download_verification_path=fx["dv_path"],
        manifest_path=fx["manifest_path"],
        expected_training_commit="deadbeef" * 5,
    )
    assert res["all_verified"] is True, res["issues"]
    assert res["best_vs_last_max_abs_weight_diff"] == 0.0
    assert res["checkpoints"]["best.pt"]["strict_architecture_load_ok"] is True

    # Confirm post-review immutability check passes
    post_ok = verify_original_artifacts_unmodified_v2(fx["run_dir"], res["original_file_hashes"])
    assert post_ok["all_unmodified"] is True

    # Wrong expected commit must fail cleanly
    res_bad_commit = verify_recovered_pilot_artifacts_v2(
        recovered_run_dir=fx["run_dir"],
        download_verification_path=fx["dv_path"],
        manifest_path=fx["manifest_path"],
        expected_training_commit="0" * 40,
    )
    assert res_bad_commit["all_verified"] is False
    assert any("git_commit" in msg for msg in res_bad_commit["issues"])

    # Tampering with a recovered report must be caught by both checks
    (fx["run_dir"] / "epoch_history.json").write_text('{"history": []}', encoding="utf-8")
    post_tampered = verify_original_artifacts_unmodified_v2(fx["run_dir"], res["original_file_hashes"])
    assert post_tampered["all_unmodified"] is False


def test_outer_test_lock_enforced_in_review_reproduction(tmp_path: Path) -> None:
    fx = _make_synthetic_recovered_run(tmp_path)
    with pytest.raises(ValueError, match="Outer-test predictions are LOCKED"):
        reproduce_inner_validation_review_v2(
            checkpoint_path=fx["run_dir"] / "checkpoints" / "best.pt",
            run_metadata=fx["run_meta"],
            data_dir=fx["data_dir"],
            output_dir=tmp_path / "out_locked",
            device=torch.device("cpu"),
            manifest_path=fx["manifest_path"],
            partition="test",
            case_dicts_override=fx["cases"],
            allow_synthetic_override=True,
        )


def test_review_reproduction_comparison_weakness_and_plots(tmp_path: Path) -> None:
    fx = _make_synthetic_recovered_run(tmp_path)
    out_dir = tmp_path / "m3b_out"
    repro = reproduce_inner_validation_review_v2(
        checkpoint_path=fx["run_dir"] / "checkpoints" / "best.pt",
        run_metadata=fx["run_meta"],
        data_dir=fx["data_dir"],
        output_dir=out_dir,
        device=torch.device("cpu"),
        manifest_path=fx["manifest_path"],
        save_predictions=True,
        case_dicts_override=fx["cases"],
        allow_synthetic_override=True,
    )
    assert repro["image_only_inference"] is True
    assert repro["outer_test_locked"] is True
    assert repro["n_scans"] == 4
    assert repro["n_patients"] == 2

    comp = compare_reproduced_vs_saved_v2(repro, fx["best_val_summary"])
    assert comp["has_material_discrepancy"] is False
    assert comp["selection_score_diff"]["abs_diff"] == pytest.approx(0.0, abs=1e-12)
    assert comp["case_level_summary"]["max_abs_diff"] == pytest.approx(0.0, abs=1e-12)

    weak = analyze_pilot_weaknesses_v2(repro["case_diagnostics"], repro["pooled_confusion_5x5"])
    assert weak["netc_failure_analysis"]["n_ref_present_scans"] == 2
    assert weak["et_absent_fp_analysis"]["n_et_absent_scans"] == 2
    assert weak["rc_absent_fp_analysis"]["n_rc_absent_scans"] == 2

    sel = select_review_overlay_cases_v2(repro["case_diagnostics"])
    cats = [s["category"] for s in sel["selected_cases"]]
    assert "worst_overall" in cats
    assert "median_overall" in cats
    assert "strong_all4_present" in cats

    # Render all review figures and verify non-empty PNG outputs
    fig_dir = out_dir / "figures"
    p_curves = Path(plot_review_learning_curves_v2(fx["history"], fig_dir / "curves.png"))
    p_all = Path(plot_all_vs_present_dice_v2(repro["per_region_summary"], repro["primary_macro_4"], fig_dir / "all_vs_pres.png"))
    p_pt = Path(plot_patient_level_review_v2(repro["patient_rows"], repro["case_diagnostics"], fig_dir / "patient.png"))
    p_diag = Path(plot_failure_diagnostics_v2(weak, fig_dir / "diag.png"))
    for p in (p_curves, p_all, p_pt, p_diag):
        assert p.is_file() and p.stat().st_size > 10_000

    first_d = repro["case_diagnostics"][0]
    cid = first_d["case_id"]
    t1c = np.asarray(nib.load(str(fx["data_dir"] / cid / f"{cid}-t1c.nii")).get_fdata(dtype=np.float32))
    ref = np.rint(np.asarray(nib.load(str(fx["data_dir"] / cid / f"{cid}-seg.nii")).dataobj)).astype(np.uint8)
    pred = np.rint(np.asarray(nib.load(first_d["pred_nifti_path"]).dataobj)).astype(np.uint8)
    ov_meta = plot_review_triplanar_overlay_v2(
        t1c,
        ref,
        pred,
        fig_dir / f"ov_{cid}.png",
        case_id=cid,
        patient_id=first_d["patient_id"],
        role_label="Synthetic Review Overlay",
        mri_sequence="t1c",
        native_shape=first_d["native_shape"],
        spacing_mm=first_d["spacing_mm"],
        axcodes=first_d["axcodes"],
        case_diagnostic=first_d,
    )
    assert Path(ov_meta["output_path"]).is_file()
    assert Path(ov_meta["output_path"]).stat().st_size > 10_000


def test_m3a_notebook_post_training_visualization_cell_executes_cleanly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Regression test for Milestone 3A Cell 8 (id='m3a-16'):
    Actually execute the notebook's post-training visualization code branch
    (curves, patient summary, and native-space overlay rendering) in a fresh
    namespace on a small synthetic fixture. Would have caught the missing
    ``import numpy as np`` NameError before cloud training.
    """
    fx = _make_synthetic_recovered_run(tmp_path)
    nb = json.loads(M3A_NOTEBOOK_PATH.read_text(encoding="utf-8"))
    cell8 = next(c for c in nb["cells"] if c.get("id") == "m3a-16")
    cell_src = "".join(cell8["source"])
    assert "import numpy as np" in cell_src, "Codex's numpy import must be preserved in M3A Cell 8."

    # Patch build_eval_loader_v2 so Cell 8 uses the small synthetic 4-case val fixture
    from src.cranovision.data import loaders_v2

    orig_build_eval = loaders_v2.build_eval_loader_v2

    def _patched_build_eval_loader_v2(*args: Any, **kwargs: Any):
        kwargs["case_dicts_override"] = fx["cases"]
        kwargs["allow_synthetic_override"] = True
        kwargs["preprocess_config"] = fx["pilot_cfg"].preprocess_config
        return orig_build_eval(*args, **kwargs)

    monkeypatch.setattr(loaders_v2, "build_eval_loader_v2", _patched_build_eval_loader_v2)

    # Execute Cell 8 in a clean namespace containing ONLY the prior notebook state
    # (explicitly WITHOUT pre-importing numpy, so Cell 8 must import np itself!)
    ns: Dict[str, Any] = {
        "json": json,
        "PERSISTENT_RUN_DIR": fx["run_dir"],
        "DATA_DIR": fx["data_dir"],
        "MANIFEST_PATH": fx["manifest_path"],
        "CACHE_DIR": tmp_path / "m3a_cell8_cache",
        "SEED": 1234,
        "PILOT_CFG": fx["pilot_cfg"],
        "DEVICE": torch.device("cpu"),
    }
    exec(compile(cell_src, str(M3A_NOTEBOOK_PATH) + "#m3a-16", "exec"), ns)

    fig_dir = fx["run_dir"] / "figures"
    assert (fig_dir / "pilot_training_curves.png").is_file()
    assert (fig_dir / "pilot_patient_summary.png").is_file()
    overlays = list(fig_dir.glob("inner_val_overlay_*.png"))
    assert len(overlays) >= 1, "Cell 8 must render at least one measured inner-val overlay PNG."
    for ov in overlays:
        assert ov.stat().st_size > 10_000


def test_zero_background_diagnostics_preserve_buffers_and_dropout_eval(tmp_path: Path) -> None:
    """
    Verify the Milestone 3B inference-only zero-background diagnostic extension:
      - Audits all-four-zero MRI predictions across synthetic validation scans.
      - Inspects BatchNorm3d stats + pure-zero probe without mutating weights/buffers.
      - Traces coordinates through preprocessing, raw windows, blending, and restoration.
      - Runs the exploratory BN batch-stat probe with Dropout strictly disabled and
        zero mutation to original model weights or BatchNorm buffers.
      - Renders the 3-panel diagnostic figure cleanly.
    """
    fx = _make_synthetic_recovered_run(tmp_path)
    out_dir = tmp_path / "m3b_diag_out"
    repro = reproduce_inner_validation_review_v2(
        checkpoint_path=fx["run_dir"] / "checkpoints" / "best.pt",
        run_metadata=fx["run_meta"],
        data_dir=fx["data_dir"],
        output_dir=out_dir,
        device=torch.device("cpu"),
        manifest_path=fx["manifest_path"],
        save_predictions=True,
        case_dicts_override=fx["cases"],
        allow_synthetic_override=True,
    )

    z4_audit = audit_all_four_zero_predictions_v2(repro["case_diagnostics"], fx["data_dir"])
    assert z4_audit["n_scans_total"] == 4
    assert z4_audit["n_scans_with_outside_crop_pred"] == 0
    assert "Not a clinically verified brain mask" in z4_audit["mask_definition"]

    ck = torch.load(fx["run_dir"] / "checkpoints" / "best.pt", map_location="cpu", weights_only=False)
    model = build_attention_unet_v2(ATTENTION_UNET_PRESETS_V2["smoke_reduced"])
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()

    bn_probe = inspect_checkpoint_batchnorm_and_zero_probe_v2(
        model,
        torch.device("cpu"),
        patch_size=(32, 32, 32),
        use_amp=False,
    )
    assert bn_probe["n_batchnorm3d_layers"] > 0
    assert bn_probe["all_dropout_layers_eval"] is True
    assert bn_probe["all_parameters_finite"] is True
    assert bn_probe["all_buffers_finite"] is True
    assert bn_probe["batchnorm_buffers_unchanged"] is True
    assert bn_probe["pure_zero_input_probes"]["fp32"]["all_logits_finite"] is True

    sw_cfg = SlidingWindowConfigV2(
        roi_size=(32, 32, 32),
        overlap=0.25,
        blend_mode="gaussian",
        sw_batch_size=1,
        use_amp=False,
    )
    trace = trace_zero_background_pipeline_v2(
        model=model,
        case_ids=[fx["cases"][0]["case_id"], fx["cases"][-1]["case_id"]],
        data_dir=fx["data_dir"],
        preprocess_config=fx["pilot_cfg"].preprocess_config,
        sw_config=sw_cfg,
        device=torch.device("cpu"),
        include_exploratory_bn_probe=True,
    )
    assert trace["original_weights_unchanged"] is True
    assert trace["original_batchnorm_buffers_unchanged"] is True
    assert len(trace["traced_cases"]) == 2
    for tc in trace["traced_cases"]:
        assert tc["restoration_stage"]["exact_count_preserved"] is True
        coord = tc["traced_coordinate"]
        assert all(v == 0.0 for v in coord["raw_native_intensities"].values())
        assert all(v == 0.0 for v in coord["preprocessed_intensities"].values())
        assert coord["post_blend_pred_class"] == coord["restored_native_pred_class"]
        ep = tc["exploratory_bn_batchstat_probe"]
        assert ep is not None
        assert ep["all_dropout_layers_eval"] is True
        assert "NOT a valid trained normalization ablation" in ep["disclaimer"]

    diag_png = Path(
        plot_zero_background_diagnostic_v2(
            z4_audit,
            bn_probe,
            trace,
            out_dir / "figures" / "m3b_zero_background_diagnostic.png",
        )
    )
    assert diag_png.is_file() and diag_png.stat().st_size > 10_000

