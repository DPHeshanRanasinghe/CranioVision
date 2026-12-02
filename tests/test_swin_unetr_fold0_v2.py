"""Focused unit & integration tests for the corrected 5-class SwinUNETR Fold 0 baseline (v2)."""
from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path
from typing import Any, Dict, List

import nibabel as nib
import numpy as np
import pytest
import torch

from src.cranovision.analysis.dataset_audit import compute_file_sha256
from src.cranovision.data.loaders_v2 import AugmentationConfigV2, PatchSamplingConfigV2
from src.cranovision.data.preprocessing_v2 import MODALITY_ORDER_V2, PreprocessConfigV2
from src.cranovision.training import pilot_train_v2, swin_unetr_fold0_v2
from src.cranovision.training.swin_unetr_fold0_v2 import (
    SWIN_UNETR_DEFAULT_SEED,
    SWIN_UNETR_EXPECTED_PARAMS_F24,
    SWIN_UNETR_EXPECTED_PARAMS_F48,
    SWIN_UNETR_MONAI_PACKAGE_PIN,
    SWIN_UNETR_PRESETS_V2,
    SwinUNETRArchConfigV2,
    SwinUNETRFold0ConfigV2,
    build_swin_unetr_pipeline_comparison_spec_v2,
    build_swin_unetr_v2,
    check_monai_version_pin_v2,
    evaluate_swin_unetr_best_and_last_v2,
    evaluate_swin_unetr_native_val_v2,
    run_swin_unetr_fold0_baseline_v2,
    run_swin_unetr_t4_preflight_v2,
    stage_swin_unetr_resumed_run_dir_v2,
    validate_swin_unetr_resume_compatibility_v2,
    verify_swin_unetr_output_isolation_v2,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
KAGGLE_NOTEBOOK_PATH = REPO_ROOT / "research" / "training" / "swin_unetr_fold0_baseline_kaggle.ipynb"


def _write_synthetic_brats_case(
    root: Path,
    case_id: str,
    *,
    patient_id: str,
    partition: str,
    shape: tuple[int, int, int] = (64, 64, 64),
    include_et_and_netc: bool = True,
    seed: int = 0,
) -> Dict[str, Any]:
    """Create a tiny valid 5-file BraTS-GLI 2024 case (.nii.gz) for CPU unit tests."""
    rng = np.random.default_rng(seed)
    cdir = root / case_id
    cdir.mkdir(parents=True, exist_ok=True)
    affine = np.eye(4, dtype=np.float32)

    # Nonzero brain ball in center so nonzero-MRI crop retains spatial extent cleanly
    grid = np.indices(shape)
    c = np.array(shape) / 2.0
    dist2 = sum((grid[i] - c[i]) ** 2 for i in range(3))
    brain = dist2 <= (min(shape) * 0.42) ** 2

    img_paths: List[str] = []
    for m_idx, mod in enumerate(MODALITY_ORDER_V2):
        vol = np.zeros(shape, dtype=np.float32)
        vol[brain] = (rng.normal(loc=500.0 + 50.0 * m_idx, scale=60.0, size=int(brain.sum()))).astype(np.float32)
        vol[brain] = np.clip(vol[brain], 10.0, None)
        p = cdir / f"{case_id}-{mod}.nii.gz"
        nib.save(nib.Nifti1Image(vol, affine), str(p))
        img_paths.append(str(p))

    seg = np.zeros(shape, dtype=np.uint8)
    # SNFH (2) and RC (4) always present inside brain
    seg[dist2 <= (min(shape) * 0.25) ** 2] = 2
    seg[24:32, 24:32, 24:32] = 4
    if include_et_and_netc:
        seg[32:40, 32:40, 32:40] = 3  # ET
        seg[36:40, 36:40, 36:40] = 1  # NETC
    seg_path = cdir / f"{case_id}-seg.nii.gz"
    nib.save(nib.Nifti1Image(seg, affine), str(seg_path))
    return {
        "case_id": case_id,
        "patient_id": patient_id,
        "partition": partition,
        "image": img_paths,
        "label": str(seg_path),
    }


def _make_tiny_cpu_config(
    *,
    run_training: bool = True,
    max_epochs: int = 2,
    val_every_n_epochs: int = 1,
    seed: int = SWIN_UNETR_DEFAULT_SEED,
) -> SwinUNETRFold0ConfigV2:
    tiny_patch = (64, 64, 64)
    return SwinUNETRFold0ConfigV2(
        run_id="swin_unetr_unit_test_tiny",
        model_preset="swin_unetr_f24",
        pretrained_weights=None,
        use_checkpoint=True,
        patch_size=tiny_patch,
        sw_roi_size=tiny_patch,
        sw_overlap=0.25,
        batch_size=1,
        grad_accum_steps=1,
        max_epochs=max_epochs,
        samples_per_epoch=2,
        val_every_n_epochs=val_every_n_epochs,
        early_stopping_enabled=True,
        early_stopping_patience=5,
        early_stopping_min_delta=0.002,
        use_amp=False,
        seed=seed,
        num_workers=0,
        pin_memory=False,
        cache_mode="memory",
        val_n_bootstrap=20,
        preprocess_config=PreprocessConfigV2(min_spatial_size=tiny_patch),
        sampling_config=PatchSamplingConfigV2(patch_size=tiny_patch, foreground_prob=0.67),
        aug_config=AugmentationConfigV2(enabled=False),
        run_training=run_training,
    )


def test_config_invariants_guards_and_disclosures() -> None:
    cfg = SwinUNETRFold0ConfigV2()
    assert cfg.run_training is False
    assert cfg.fold == 0
    assert cfg.outer_test_locked is True
    assert cfg.pretrained_weights is None
    assert cfg.use_checkpoint is True
    assert cfg.use_amp is True
    assert cfg.seed == SWIN_UNETR_DEFAULT_SEED
    assert cfg.max_epochs == 50
    assert cfg.val_every_n_epochs == 2
    assert cfg.loss_config.ce_class_weights is None
    assert cfg.to_dict()["monai_version_pin"] == SWIN_UNETR_MONAI_PACKAGE_PIN
    assert cfg.to_dict()["planned_max_optimizer_updates_full_fold0"] == 5900

    with pytest.raises(ValueError, match="Fold 0"):
        SwinUNETRFold0ConfigV2(fold=1)
    with pytest.raises(ValueError, match="outer_test_locked"):
        SwinUNETRFold0ConfigV2(outer_test_locked=False)
    with pytest.raises(ValueError, match="fresh weights"):
        SwinUNETRFold0ConfigV2(pretrained_weights="model_swinvit.pt")
    with pytest.raises(ValueError, match="multiples of 32"):
        SwinUNETRFold0ConfigV2(
            patch_size=(100, 100, 100),
            sampling_config=PatchSamplingConfigV2(patch_size=(100, 100, 100)),
        )
    with pytest.raises(ValueError, match=">= 64"):
        SwinUNETRFold0ConfigV2(
            patch_size=(32, 32, 32),
            sampling_config=PatchSamplingConfigV2(patch_size=(32, 32, 32)),
        )
    with pytest.raises(ValueError, match="use_v2=False"):
        SwinUNETRArchConfigV2(use_v2=True)

    spec = build_swin_unetr_pipeline_comparison_spec_v2(cfg)
    assert spec["dataset_provenance"]["case_id_membership_verified"] is True
    assert spec["dataset_provenance"]["official_content_equivalence_verified"] is False
    assert "differing_components" in spec["vs_attention_unet_m3d_m3e"]
    assert "differing_components" in spec["vs_nnunet_v2_3d_fullres"]


def test_pinned_monai_param_counts_and_fresh_seed_determinism() -> None:
    pin = check_monai_version_pin_v2(strict=True)
    assert pin["matches_pin"] is True
    assert pin["installed_version"] == "1.5.2"

    # Full baseline preset f48 exact parameter count & normalization inventory
    m_f48, meta_f48 = build_swin_unetr_v2(SWIN_UNETR_PRESETS_V2["swin_unetr_f48"], seed=20260501, strict_monai_pin=True)
    assert meta_f48["parameter_counts"]["total"] == SWIN_UNETR_EXPECTED_PARAMS_F48
    assert meta_f48["parameter_counts"]["trainable"] == SWIN_UNETR_EXPECTED_PARAMS_F48
    assert meta_f48["normalization_summary"]["n_batchnorm3d"] == 0
    assert meta_f48["normalization_summary"]["n_instancenorm3d_nonaffine"] == 26
    assert meta_f48["normalization_summary"]["n_layernorm"] == 20
    del m_f48

    # Fresh-weight determinism on f24 preset
    m1, meta1 = build_swin_unetr_v2(SWIN_UNETR_PRESETS_V2["swin_unetr_f24"], seed=20260501, strict_monai_pin=True)
    m2, _ = build_swin_unetr_v2(SWIN_UNETR_PRESETS_V2["swin_unetr_f24"], seed=20260501, strict_monai_pin=True)
    m3, _ = build_swin_unetr_v2(SWIN_UNETR_PRESETS_V2["swin_unetr_f24"], seed=20260502, strict_monai_pin=True)

    assert meta1["parameter_counts"]["total"] == SWIN_UNETR_EXPECTED_PARAMS_F24
    sd1, sd2, sd3 = m1.state_dict(), m2.state_dict(), m3.state_dict()
    for k in sd1:
        assert torch.equal(sd1[k], sd2[k]), f"Same seed differed on {k}"
    n_diff = sum(1 for k in sd1 if not torch.equal(sd1[k], sd3[k]))
    assert n_diff > 100, "Different seeds should produce distinct fresh weights"


def test_output_isolation_guard(tmp_path: Path) -> None:
    out_dir = tmp_path / "swin_unetr_fold0_baseline"
    ref_nnu = tmp_path / "nnunet_v2_fold0_pilot"
    ref_m3e = tmp_path / "m3e_fold0_instancenorm_cew5_50ep"

    res = verify_swin_unetr_output_isolation_v2(output_dir=out_dir, forbidden_roots=[ref_nnu, ref_m3e])
    assert res["isolated"] is True

    with pytest.raises(ValueError, match="overlaps forbidden"):
        verify_swin_unetr_output_isolation_v2(output_dir=ref_nnu, forbidden_roots=[ref_nnu])
    with pytest.raises(ValueError, match="overlaps forbidden"):
        verify_swin_unetr_output_isolation_v2(output_dir=ref_nnu / "nested", forbidden_roots=[ref_nnu])


def test_bounded_actual_step_preflight_and_run_training_false_gate(tmp_path: Path) -> None:
    cfg_off = _make_tiny_cpu_config(run_training=False)

    # Gate check: run_training=False returns immediately without creating checkpoints
    gate_res = run_swin_unetr_fold0_baseline_v2(
        config=cfg_off,
        data_dir=tmp_path,
        run_dir=tmp_path / "run_off",
        cache_dir=tmp_path / "cache_off",
        device=torch.device("cpu"),
    )
    assert gate_res["training_executed"] is False
    assert not (tmp_path / "run_off" / "checkpoints" / "last.pt").exists()

    # Actual-step preflight check on tiny 32^3 CPU patch
    pf = run_swin_unetr_t4_preflight_v2(
        config=cfg_off,
        device=torch.device("cpu"),
        n_warmup_steps=1,
        n_timed_steps=2,
        strict_monai_pin=True,
    )
    assert pf["status"] == "PASS"
    assert pf["measured_model_step"]["step_type"] == "actual_SoftmaxDiceCELossV2_forward_backward_clip_AdamW"
    assert pf["measured_model_step"]["n_timed_steps"] == 2
    assert pf["measured_model_step"]["all_losses_finite"] is True
    assert pf["measured_model_step"]["all_grads_finite"] is True
    assert pf["rough_end_to_end_t4_estimate"]["is_guaranteed"] is False


def test_per_epoch_checkpoint_resume_and_native_eval_best_last(tmp_path: Path) -> None:
    data_dir = tmp_path / "brats_synth"
    train_dicts: List[Dict[str, Any]] = [
        _write_synthetic_brats_case(
            data_dir, "BraTS-GLI-90001-100", patient_id="BraTS-GLI-90001", partition="train", include_et_and_netc=True, seed=1
        ),
        _write_synthetic_brats_case(
            data_dir, "BraTS-GLI-90002-100", patient_id="BraTS-GLI-90002", partition="train", include_et_and_netc=True, seed=2
        ),
    ]
    val_dicts: List[Dict[str, Any]] = [
        _write_synthetic_brats_case(
            data_dir, "BraTS-GLI-90003-100", patient_id="BraTS-GLI-90003", partition="val", include_et_and_netc=True, seed=3
        ),
        _write_synthetic_brats_case(
            data_dir, "BraTS-GLI-90004-100", patient_id="BraTS-GLI-90004", partition="val", include_et_and_netc=False, seed=4
        ),
    ]

    cfg = _make_tiny_cpu_config(run_training=True, max_epochs=2)
    run_dir_s1 = tmp_path / "run_session1"
    run_dir_s2 = tmp_path / "run_session2"
    cache_dir = tmp_path / "cache"

    # Session 1: run 1 epoch only (interrupted_partial) -> saves last.pt and best.pt
    res1 = run_swin_unetr_fold0_baseline_v2(
        config=cfg,
        data_dir=data_dir,
        run_dir=run_dir_s1,
        cache_dir=cache_dir,
        device=torch.device("cpu"),
        max_epochs_this_session=1,
        verbose_epoch_log=False,
        strict_monai_pin=True,
        train_case_dicts_override=train_dicts,
        val_case_dicts_override=val_dicts,
        allow_synthetic_override=True,
    )
    assert res1["training_executed"] is True
    assert res1["epochs_completed"] == 1
    assert res1["run_status"] == "interrupted_partial"
    assert (run_dir_s1 / "checkpoints" / "last.pt").is_file()
    assert (run_dir_s1 / "checkpoints" / "best.pt").is_file()

    # Incompatible config resume MUST be rejected (e.g., changed seed or preset)
    cfg_wrong_seed = _make_tiny_cpu_config(run_training=True, max_epochs=2, seed=SWIN_UNETR_DEFAULT_SEED + 99)
    with pytest.raises(ValueError, match="Incompatible SwinUNETR"):
        validate_swin_unetr_resume_compatibility_v2(cfg.to_dict(), cfg_wrong_seed.to_dict())

    # Session 2: stage from run_dir_s1 into fresh run_dir_s2 and finish epoch 2
    res2 = run_swin_unetr_fold0_baseline_v2(
        config=cfg,
        data_dir=data_dir,
        run_dir=run_dir_s2,
        cache_dir=cache_dir,
        device=torch.device("cpu"),
        resume_from_run_dir=run_dir_s1,
        verbose_epoch_log=False,
        strict_monai_pin=True,
        train_case_dicts_override=train_dicts,
        val_case_dicts_override=val_dicts,
        allow_synthetic_override=True,
    )
    assert res2["epochs_completed"] == 2
    assert res2["run_status"] == "completed"
    assert (run_dir_s2 / "resume_staging_verification.json").is_file()

    # Outer-test lock check: partition='test' MUST be refused unconditionally
    m_dummy, _ = build_swin_unetr_v2(SWIN_UNETR_PRESETS_V2["swin_unetr_f24"], seed=1)
    with pytest.raises(ValueError, match="STRICTLY LOCKED"):
        evaluate_swin_unetr_native_val_v2(
            model=m_dummy,
            val_loader=[],
            sw_config=None,  # type: ignore[arg-type]
            device=torch.device("cpu"),
            partition="test",
        )

    # Full native evaluation of both best.pt and last.pt
    eval_res = evaluate_swin_unetr_best_and_last_v2(
        config=cfg,
        run_dir=run_dir_s2,
        data_dir=data_dir,
        cache_dir=cache_dir,
        device=torch.device("cpu"),
        save_predictions=True,
        val_case_dicts_override=val_dicts,
        allow_synthetic_override=True,
        strict_monai_pin=True,
    )
    assert (run_dir_s2 / "native_val_eval_best.json").is_file()
    assert (run_dir_s2 / "native_val_eval_last.json").is_file()
    assert (run_dir_s2 / "native_val_eval_combined_summary.json").is_file()

    best_ev = eval_res["best_eval"]
    assert best_ev["outer_test_locked"] is True
    assert best_ev["n_patients"] == 2
    assert best_ev["n_scans"] == 2
    assert "ET" in best_ev["per_region_metrics"]
    assert "NETC" in best_ev["per_region_metrics"]
    # Explicit separation of defined-only HD95 (with counts) vs penalized HD95
    et_reg = best_ev["per_region_metrics"]["ET"]
    assert "n_scans_contributing" in et_reg["defined_only_hd95_mm"]
    assert "n_patients_contributing" in et_reg["defined_only_hd95_mm"]
    assert "n_excluded_fn_empty_pred" in et_reg["defined_only_hd95_mm"]
    assert et_reg["penalized_hd95_mm"]["penalty_mm"] == 337.0
    # ET/NETC misses, empty-reference FPs, all-4-zero-MRI audit, and patient-level table
    assert best_ev["et_and_netc_miss_audit"]["ET"]["n_present_ref_scans"] == 1
    assert best_ev["empty_reference_fp_audit"]["ET"]["n_empty_ref_scans"] == 1
    assert best_ev["all_four_zero_mri_audit"]["n_scans_audited"] == 2
    assert len(best_ev["patient_level_results"]) == 2


def test_native_validation_reads_nested_raw_modalities_for_zero_mri_audit(tmp_path: Path, monkeypatch) -> None:
    """Exercise the real disk audit skipped by the original synthetic runner tests."""
    cid = "BraTS-GLI-90005-100"
    case = _write_synthetic_brats_case(
        tmp_path, cid, patient_id="BraTS-GLI-90005", partition="val", seed=5
    )
    # Resolve MRI paths without requiring a segmentation in the raw audit.
    Path(case["label"]).unlink()
    # The evaluation loader still needs its reference, stored separately.
    label_path = tmp_path / "reference.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((64, 64, 64), dtype=np.uint8), np.eye(4)), label_path)
    case["label"] = str(label_path)
    loader, _ = swin_unetr_fold0_v2.build_eval_loader_v2(
        data_dir=tmp_path, case_dicts_override=[case], allow_synthetic_override=True,
        preprocess_config=PreprocessConfigV2(min_spatial_size=(64, 64, 64)),
        cache_mode="memory", num_workers=0,
    )
    def fake_infer(model, image, *, config, device):
        return {"pred_labels_pp": np.full(tuple(image.shape[-3:]), 4, dtype=np.uint8)}
    monkeypatch.setattr(swin_unetr_fold0_v2, "sliding_window_infer_v2", fake_infer)
    result = evaluate_swin_unetr_native_val_v2(
        model=torch.nn.Identity(), val_loader=loader, sw_config=None,
        device=torch.device("cpu"), data_dir=tmp_path, n_bootstrap=2,
        save_predictions_dir=tmp_path / "predictions",
    )
    nonzero_any = np.zeros((64, 64, 64), dtype=bool)
    for path in case["image"]:
        nonzero_any |= np.asarray(nib.load(path).dataobj) != 0
    assert not nonzero_any.all()
    row = result["all_four_zero_mri_audit"]["per_scan"][0]
    assert row["all_four_zero_mri_voxels"] == int((~nonzero_any).sum())
    pred = np.asarray(nib.load(tmp_path / "predictions" / f"{cid}_pred.nii.gz").dataobj)
    expected_fp = int(((pred > 0) & ~nonzero_any).sum())
    assert expected_fp > 0
    assert row["pred_fg_on_all_four_zero_mri_voxels"] == expected_fp


def test_kaggle_notebook_hygiene_and_actual_helper_signatures() -> None:
    assert KAGGLE_NOTEBOOK_PATH.is_file(), f"Missing notebook: {KAGGLE_NOTEBOOK_PATH}"
    nb = json.loads(KAGGLE_NOTEBOOK_PATH.read_text(encoding="utf-8"))

    all_code_src: List[str] = []
    imported_callables: Dict[str, Any] = {}
    helper_modules = {
        "src.cranovision.training.swin_unetr_fold0_v2": swin_unetr_fold0_v2,
        "src.cranovision.training.pilot_train_v2": pilot_train_v2,
    }

    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        assert cell.get("outputs") == [], f"Code cell {idx} must have 0 outputs."
        assert cell.get("execution_count") is None, f"Code cell {idx} must have execution_count=None."
        src = "".join(cell["source"])
        all_code_src.append(src)
        tree = ast.parse(src, filename=f"cell_{idx}")

        # Track imported helper functions/classes from our modules
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module in helper_modules:
                mod = helper_modules[node.module]
                for alias in node.names:
                    obj = getattr(mod, alias.name)
                    if callable(obj):
                        imported_callables[alias.asname or alias.name] = obj

    full_src = "\n".join(all_code_src)
    assert "RUN_TRAINING: bool = False" in full_src
    assert 'MONAI_PACKAGE_PIN = "monai==1.5.2"' in full_src
    assert "PINNED_COMMIT_SHA: str | None = None" in full_src
    assert "src.cranovision.models.swin_unetr" not in full_src

    # Verify EVERY notebook call to imported helpers binds cleanly to the real Python signature!
    verified_calls: List[str] = []
    for idx, src in enumerate(all_code_src):
        tree = ast.parse(src, filename=f"cell_{idx}")
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                fname = node.func.id
                if fname in imported_callables:
                    sig = inspect.signature(imported_callables[fname])
                    pos_dummies = [object() for _ in node.args]
                    kw_dummies = {kw.arg: object() for kw in node.keywords if kw.arg is not None}
                    # Must bind completely (catches typos, wrong kwargs, and missing required params)
                    sig.bind(*pos_dummies, **kw_dummies)
                    verified_calls.append(fname)

    expected_called = {
        "check_monai_version_pin_v2",
        "verify_swin_unetr_output_isolation_v2",
        "_find_brats_cases_root",
        "verify_cohort_against_audited_v2",
        "SwinUNETRFold0ConfigV2",
        "build_swin_unetr_pipeline_comparison_spec_v2",
        "run_swin_unetr_t4_preflight_v2",
        "run_swin_unetr_fold0_baseline_v2",
        "evaluate_swin_unetr_best_and_last_v2",
    }
    assert expected_called.issubset(set(verified_calls)), (
        f"Missing expected helper calls in notebook: {expected_called - set(verified_calls)}"
    )


def _snapshot_tree_hashes(root: Path) -> Dict[str, str]:
    return {
        str(p.relative_to(root)): compute_file_sha256(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _build_two_train_two_val_cases(data_dir: Path) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    train_dicts = [
        _write_synthetic_brats_case(
            data_dir, "BraTS-GLI-91001-100", patient_id="BraTS-GLI-91001", partition="train", include_et_and_netc=True, seed=11
        ),
        _write_synthetic_brats_case(
            data_dir, "BraTS-GLI-91002-100", patient_id="BraTS-GLI-91002", partition="train", include_et_and_netc=True, seed=12
        ),
    ]
    val_dicts = [
        _write_synthetic_brats_case(
            data_dir, "BraTS-GLI-91003-100", patient_id="BraTS-GLI-91003", partition="val", include_et_and_netc=True, seed=13
        ),
        _write_synthetic_brats_case(
            data_dir, "BraTS-GLI-91004-100", patient_id="BraTS-GLI-91004", partition="val", include_et_and_netc=False, seed=14
        ),
    ]
    return train_dicts, val_dicts


def test_abrupt_interruption_before_first_validation_recovers_to_fresh_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Abrupt crash right AFTER epoch-0 last.pt is saved (before first validation at
    val_every_n_epochs=2, before epoch_history.json / epoch run_metadata.json flush,
    and before normal finalization) must recover cleanly into a fresh directory.
    """
    data_dir = tmp_path / "brats_crash_preval"
    train_dicts, val_dicts = _build_two_train_two_val_cases(data_dir)
    cfg = _make_tiny_cpu_config(run_training=True, max_epochs=2, val_every_n_epochs=2)
    crashed_dir = tmp_path / "run_crashed_preval"
    recovered_dir = tmp_path / "run_recovered_preval"
    cache_dir = tmp_path / "cache_preval"

    orig_write_json = swin_unetr_fold0_v2._write_json_atomic
    hist_writes = {"count": 0}

    def _crash_on_epoch0_history(path: Path, payload: Any) -> Path:
        if Path(path).name == "epoch_history.json":
            hist_writes["count"] += 1
            # 1st write is startup empty history; 2nd write is right after epoch-0 last.pt
            if hist_writes["count"] == 2:
                raise RuntimeError("Simulated abrupt termination after epoch-0 last.pt")
        return orig_write_json(path, payload)

    monkeypatch.setattr(swin_unetr_fold0_v2, "_write_json_atomic", _crash_on_epoch0_history)
    with pytest.raises(RuntimeError, match="Simulated abrupt termination"):
        run_swin_unetr_fold0_baseline_v2(
            config=cfg,
            data_dir=data_dir,
            run_dir=crashed_dir,
            cache_dir=cache_dir,
            device=torch.device("cpu"),
            verbose_epoch_log=False,
            strict_monai_pin=True,
            train_case_dicts_override=train_dicts,
            val_case_dicts_override=val_dicts,
            allow_synthetic_override=True,
        )
    monkeypatch.undo()

    # Verify crashed state: startup run_metadata exists (epochs_completed=0), last.pt at ep 0, no best.pt yet
    assert (crashed_dir / "run_metadata.json").is_file()
    meta_crashed = json.loads((crashed_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert meta_crashed["run_status"] == "in_progress"
    assert meta_crashed["epochs_completed"] == 0
    assert (crashed_dir / "checkpoints" / "last.pt").is_file()
    assert not (crashed_dir / "checkpoints" / "best.pt").exists()

    pre_hashes = _snapshot_tree_hashes(crashed_dir)

    # Recover into a fresh directory and complete epoch 1 (first validation + best.pt creation)
    res = run_swin_unetr_fold0_baseline_v2(
        config=cfg,
        data_dir=data_dir,
        run_dir=recovered_dir,
        cache_dir=cache_dir,
        device=torch.device("cpu"),
        resume_from_run_dir=crashed_dir,
        verbose_epoch_log=False,
        strict_monai_pin=True,
        train_case_dicts_override=train_dicts,
        val_case_dicts_override=val_dicts,
        allow_synthetic_override=True,
    )
    assert _snapshot_tree_hashes(crashed_dir) == pre_hashes, "Source dir must remain untouched"
    assert res["run_status"] == "completed"
    assert res["epochs_completed"] == 2
    assert res["best_epoch"] == 1
    assert (recovered_dir / "checkpoints" / "best.pt").is_file()

    receipt = json.loads((recovered_dir / "resume_staging_verification.json").read_text(encoding="utf-8"))
    assert receipt["has_best_checkpoint"] is False
    assert receipt["source_epochs_completed"] == 1
    assert receipt["reconcile_epoch_history"] is True
    assert receipt["reconcile_run_metadata"] is True


def test_abrupt_interruption_new_best_between_best_pt_and_last_pt_recovers_consistently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Verify new-best commit order (best.pt saved BEFORE last.pt records the new
    best epoch) AND verify that an abrupt crash right after best.pt at epoch 1
    (before best_val_summary.json / last.pt) recovers into a fresh directory
    without losing or silently changing the selected epoch-1 best checkpoint.
    """
    data_dir = tmp_path / "brats_crash_newbest"
    train_dicts, val_dicts = _build_two_train_two_val_cases(data_dir)
    cfg = _make_tiny_cpu_config(run_training=True, max_epochs=3, val_every_n_epochs=2)
    crashed_dir = tmp_path / "run_crashed_newbest"
    recovered_dir = tmp_path / "run_recovered_newbest"
    cache_dir = tmp_path / "cache_newbest"

    orig_save_ckpt = swin_unetr_fold0_v2.save_checkpoint_v2
    save_order: List[tuple[int, str]] = []

    def _crash_between_best_and_last(path: Path, **kwargs: Any) -> Path:
        ep = int(kwargs["epoch"])
        name = Path(path).name
        save_order.append((ep, name))
        if ep == 1 and name == "last.pt":
            raise RuntimeError("Simulated abrupt crash between best.pt and last.pt on new-best epoch")
        return orig_save_ckpt(path, **kwargs)

    monkeypatch.setattr(swin_unetr_fold0_v2, "save_checkpoint_v2", _crash_between_best_and_last)
    with pytest.raises(RuntimeError, match="between best.pt and last.pt"):
        run_swin_unetr_fold0_baseline_v2(
            config=cfg,
            data_dir=data_dir,
            run_dir=crashed_dir,
            cache_dir=cache_dir,
            device=torch.device("cpu"),
            verbose_epoch_log=False,
            strict_monai_pin=True,
            train_case_dicts_override=train_dicts,
            val_case_dicts_override=val_dicts,
            allow_synthetic_override=True,
        )
    monkeypatch.undo()

    # Verify save order: epoch 0 saved last.pt; epoch 1 saved best.pt BEFORE attempting last.pt!
    assert save_order == [(0, "last.pt"), (1, "best.pt"), (1, "last.pt")]

    ck_best_disk = torch.load(str(crashed_dir / "checkpoints" / "best.pt"), map_location="cpu", weights_only=False)
    ck_last_disk = torch.load(str(crashed_dir / "checkpoints" / "last.pt"), map_location="cpu", weights_only=False)
    assert int(ck_best_disk["epoch"]) == 1
    assert int(ck_best_disk["extra"]["best_epoch"]) == 1
    assert int(ck_last_disk["epoch"]) == 0
    assert int(ck_last_disk["extra"]["best_epoch"]) == -1

    pre_hashes = _snapshot_tree_hashes(crashed_dir)

    # Recover into fresh directory and complete final epoch 2
    res = run_swin_unetr_fold0_baseline_v2(
        config=cfg,
        data_dir=data_dir,
        run_dir=recovered_dir,
        cache_dir=cache_dir,
        device=torch.device("cpu"),
        resume_from_run_dir=crashed_dir,
        verbose_epoch_log=False,
        strict_monai_pin=True,
        train_case_dicts_override=train_dicts,
        val_case_dicts_override=val_dicts,
        allow_synthetic_override=True,
    )
    assert _snapshot_tree_hashes(crashed_dir) == pre_hashes, "Source dir must remain untouched"
    assert res["run_status"] == "completed"
    assert res["epochs_completed"] == 3

    receipt = json.loads((recovered_dir / "resume_staging_verification.json").read_text(encoding="utf-8"))
    assert receipt["reconciled_last_from_newer_best"] is True
    assert receipt["source_epochs_completed"] == 2
    assert receipt["source_best_epoch"] == 1
    assert receipt["has_best_checkpoint"] is True

    # Selected best checkpoint & best_val_summary.json remain strictly consistent
    final_best_ckpt = torch.load(str(recovered_dir / "checkpoints" / "best.pt"), map_location="cpu", weights_only=False)
    final_best_sum = json.loads((recovered_dir / "best_val_summary.json").read_text(encoding="utf-8"))
    assert int(final_best_ckpt["epoch"]) == int(res["best_epoch"]) == int(final_best_sum["best_epoch"])


def test_abrupt_interruption_new_best_after_last_pt_and_selection_mismatch_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    1. Crash right after saving best.pt + last.pt on a new-best epoch (before
       epoch_history.json & run_metadata.json updates and before normal finalization),
       and even if run_metadata.json is missing, still recovers cleanly into a fresh dir.
    2. Unrecoverable best_epoch mismatch (last.pt at epoch 1 claims best_epoch=0
       while best.pt is missing or at epoch 1) MUST be rejected without silently
       changing selection.
    """
    data_dir = tmp_path / "brats_crash_after_last"
    train_dicts, val_dicts = _build_two_train_two_val_cases(data_dir)
    cfg = _make_tiny_cpu_config(run_training=True, max_epochs=2, val_every_n_epochs=1)
    crashed_dir = tmp_path / "run_crashed_after_last"
    recovered_dir = tmp_path / "run_recovered_after_last"
    cache_dir = tmp_path / "cache_after_last"

    orig_write_json = swin_unetr_fold0_v2._write_json_atomic
    hist_writes = {"count": 0}

    def _crash_after_epoch0_checkpoints(path: Path, payload: Any) -> Path:
        if Path(path).name == "epoch_history.json":
            hist_writes["count"] += 1
            if hist_writes["count"] == 2:
                raise RuntimeError("Simulated crash right after new-best best.pt + last.pt")
        return orig_write_json(path, payload)

    monkeypatch.setattr(swin_unetr_fold0_v2, "_write_json_atomic", _crash_after_epoch0_checkpoints)
    with pytest.raises(RuntimeError, match="new-best best.pt \\+ last.pt"):
        run_swin_unetr_fold0_baseline_v2(
            config=cfg,
            data_dir=data_dir,
            run_dir=crashed_dir,
            cache_dir=cache_dir,
            device=torch.device("cpu"),
            verbose_epoch_log=False,
            strict_monai_pin=True,
            train_case_dicts_override=train_dicts,
            val_case_dicts_override=val_dicts,
            allow_synthetic_override=True,
        )
    monkeypatch.undo()

    # Remove run_metadata.json to also exercise missing-metadata recovery
    (crashed_dir / "run_metadata.json").unlink()
    pre_hashes = _snapshot_tree_hashes(crashed_dir)

    res = run_swin_unetr_fold0_baseline_v2(
        config=cfg,
        data_dir=data_dir,
        run_dir=recovered_dir,
        cache_dir=cache_dir,
        device=torch.device("cpu"),
        resume_from_run_dir=crashed_dir,
        verbose_epoch_log=False,
        strict_monai_pin=True,
        train_case_dicts_override=train_dicts,
        val_case_dicts_override=val_dicts,
        allow_synthetic_override=True,
    )
    assert _snapshot_tree_hashes(crashed_dir) == pre_hashes
    assert res["run_status"] == "completed"
    assert res["epochs_completed"] == 2

    # Strict guard: fabricate an unrecoverable selection mismatch (last.pt at ep 1 says best_epoch=0, best.pt missing)
    corrupt_dir = tmp_path / "run_corrupt_selection"
    (corrupt_dir / "checkpoints").mkdir(parents=True)
    ck_last = torch.load(str(recovered_dir / "checkpoints" / "last.pt"), map_location="cpu", weights_only=False)
    ck_last["epoch"] = 1
    ck_last["extra"]["best_epoch"] = 0
    torch.save(ck_last, str(corrupt_dir / "checkpoints" / "last.pt"))

    with pytest.raises(ValueError, match="Refusing to silently change checkpoint selection"):
        stage_swin_unetr_resumed_run_dir_v2(
            source_run_dir=corrupt_dir,
            dest_run_dir=tmp_path / "dest_should_fail",
            live_config=cfg.to_dict(),
            expected_manifest_sha256="0" * 64,
        )

