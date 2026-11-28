"""
Milestone 2C.2 tests — End-to-End Engineering Smoke Test, Checkpoint Save/Resume
Equivalence, and Image-Only Full-Volume Sliding-Window Inference (v2).
"""
from __future__ import annotations

import ast
import subprocess
import sys
import types
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch

from src.cranovision.data.labels_v2 import NUM_CLASSES_V2
from src.cranovision.data.loaders_v2 import (
    PatientBalancedSamplerConfigV2,
    PatientBalancedScanSamplerV2,
    seed_everything_v2,
)
from src.cranovision.data.patient_splits import DEFAULT_MANIFEST_PATH
from src.cranovision.data.preprocessing_v2 import (
    MODALITY_ORDER_V2,
    load_verified_manifest_v2,
)
from src.cranovision.inference.sliding_window_v2 import (
    SlidingWindowConfigV2,
    predict_case_to_native_v2,
    score_native_prediction_against_reference_v2,
    sliding_window_infer_v2,
)
from src.cranovision.training.checkpoints_v2 import (
    load_checkpoint_v2,
    verify_checkpoint_resume_equivalence_v2,
)
from src.cranovision.training.losses_v2 import (
    DiceCELossConfigV2,
    SoftmaxDiceCELossV2,
    logits_to_labels_v2,
)
from src.cranovision.training.runtime_checks_v2 import (
    EXPECTED_HD95_PENALTY_MM_V2,
    V2_PROVENANCE_SOURCE_FILES,
    StaleKernelError,
    get_git_provenance_v2,
    validate_cloud_commit_pin_v2,
    verify_metrics_module_api_v2,
    verify_notebook_runtime_v2,
)
from src.cranovision.training.smoke_test_v2 import (
    ATTENTION_UNET_PRESETS_V2,
    DATASET_DOWNLOAD_PROVENANCE,
    SMOKE_TEST_CASE_SPECS_V2,
    AttentionUNetV2Config,
    MicroOverfitConfigV2,
    _mean_nonempty_target_dice,
    build_attention_unet_v2,
    count_model_parameters_v2,
    detect_runtime_environment_v2,
    evaluate_smoke_test_acceptance_v2,
    extract_private_archive_to_local_v2,
    plot_micro_overfit_curves_v2,
    plot_prediction_vs_reference_v2,
    prepare_and_validate_smoke_cases_v2,
    run_micro_overfit_v2,
    run_single_batch_check_v2,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_BRATS_DIR = REPO_ROOT / "data" / "raw" / "BraTS2024_small_dataset"


def _make_synthetic_batch(shape=(32, 32, 32), batch_size=1, seed=42):
    """Create a deterministic synthetic 4-channel MRI batch with all 5 classes 0..4."""
    rng = np.random.default_rng(seed)
    d, h, w = shape
    imgs = rng.normal(0.0, 0.25, size=(batch_size, 4, d, h, w)).astype(np.float32)
    lbls = np.zeros((batch_size, 1, d, h, w), dtype=np.int64)
    # Place distinct high-contrast class blocks so a tiny network can memorize cleanly
    lbls[:, 0, 4:14, 4:14, 4:14] = 1
    imgs[:, 0, 4:14, 4:14, 4:14] += 2.5
    lbls[:, 0, 14:24, 4:14, 4:14] = 2
    imgs[:, 1, 14:24, 4:14, 4:14] += 2.5
    lbls[:, 0, 4:14, 14:24, 14:24] = 3
    imgs[:, 2, 4:14, 14:24, 14:24] += 2.5
    lbls[:, 0, 14:24, 14:24, 14:24] = 4
    imgs[:, 3, 14:24, 14:24, 14:24] += 2.5
    return torch.from_numpy(imgs), torch.from_numpy(lbls)


def _tiny_smoke_config() -> AttentionUNetV2Config:
    return AttentionUNetV2Config(
        preset_name="unit_test_tiny",
        is_baseline_architecture=False,
        in_channels=4,
        out_channels=5,
        channels=(8, 16, 32),
        strides=(2, 2),
        dropout=0.0,
    )


def test_v2_smoke_modules_isolated_from_legacy() -> None:
    """None of the Milestone 2C.2 modules may import legacy 4-class training/model/inference code."""
    forbidden_exact = (
        "models.attention_unet",
        "training.trainer",
        "training.losses",
        "cranovision.config",
        "inference.predict",
        "config",
    )
    paths = [
        REPO_ROOT / "src" / "cranovision" / "training" / "checkpoints_v2.py",
        REPO_ROOT / "src" / "cranovision" / "training" / "runtime_checks_v2.py",
        REPO_ROOT / "src" / "cranovision" / "inference" / "sliding_window_v2.py",
        REPO_ROOT / "src" / "cranovision" / "training" / "smoke_test_v2.py",
    ]
    for p in paths:
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for bad in forbidden_exact:
                    assert mod != bad and not mod.endswith("." + bad), (
                        f"{p.name} imports forbidden legacy module {mod!r}"
                    )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden_exact:
                        assert alias.name != bad and not alias.name.endswith("." + bad), (
                            f"{p.name} imports forbidden legacy {alias.name!r}"
                        )


def test_attention_unet_v2_explicit_4in_5out_and_presets() -> None:
    """Explicit 4-in / 5-out contract is enforced and reduced vs baseline presets are clearly distinguished."""
    assert "smoke_reduced" in ATTENTION_UNET_PRESETS_V2
    assert "baseline_full" in ATTENTION_UNET_PRESETS_V2
    assert ATTENTION_UNET_PRESETS_V2["smoke_reduced"].is_baseline_architecture is False
    assert ATTENTION_UNET_PRESETS_V2["baseline_full"].is_baseline_architecture is True

    with pytest.raises(ValueError, match="out_channels=5"):
        AttentionUNetV2Config(
            preset_name="bad_legacy_4class",
            is_baseline_architecture=False,
            in_channels=4,
            out_channels=4,
            channels=(8, 16),
            strides=(2,),
        )

    with pytest.raises(ValueError, match="in_channels=4"):
        AttentionUNetV2Config(
            preset_name="bad_in_channels",
            is_baseline_architecture=False,
            in_channels=3,
            out_channels=5,
            channels=(8, 16),
            strides=(2,),
        )

    # Fresh weights forward check on smoke_reduced
    m_red = build_attention_unet_v2(ATTENTION_UNET_PRESETS_V2["smoke_reduced"], seed=123)
    m_base = build_attention_unet_v2(ATTENTION_UNET_PRESETS_V2["baseline_full"], seed=123)
    c_red = count_model_parameters_v2(m_red)
    c_base = count_model_parameters_v2(m_base)
    assert c_red["trainable"] < c_base["trainable"]

    x = torch.randn(1, 4, 32, 32, 32)
    m_red.eval()
    with torch.no_grad():
        out = m_red(x)
    assert tuple(out.shape) == (1, NUM_CLASSES_V2, 32, 32, 32)
    assert torch.isfinite(out).all()


def test_single_batch_check_v2_finite_loss_grads_and_update() -> None:
    """Single-batch check verifies forward, finite loss, finite non-zero gradients, and parameter updates."""
    seed_everything_v2(77)
    model = build_attention_unet_v2(_tiny_smoke_config(), seed=77)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = SoftmaxDiceCELossV2(DiceCELossConfigV2())
    x, y = _make_synthetic_batch(shape=(32, 32, 32), batch_size=2, seed=77)

    res = run_single_batch_check_v2(
        model=model,
        optimizer=opt,
        loss_fn=loss_fn,
        batch_image=x,
        batch_label=y,
        device=torch.device("cpu"),
        use_amp=False,
    )
    assert res["all_passed"] is True
    assert res["logits_shape"] == [2, 5, 32, 32, 32]
    assert res["unique_batch_labels"] == [0, 1, 2, 3, 4]
    assert np.isfinite(res["loss"])
    assert res["n_params_with_grad"] > 0
    assert res["total_grad_norm"] > 0.0
    assert res["n_params_updated"] > 0
    assert res["param_update_l2_norm"] > 0.0


def test_micro_overfit_opt_in_and_memorization_check(tmp_path: Path) -> None:
    """Opt-in flag defaults to skipped; when enabled on fixed synthetic patch, loss drops and Dice improves."""
    model = build_attention_unet_v2(_tiny_smoke_config(), seed=101)
    loss_fn = SoftmaxDiceCELossV2(DiceCELossConfigV2())
    x, y = _make_synthetic_batch(shape=(32, 32, 32), batch_size=1, seed=101)

    skipped = run_micro_overfit_v2(
        model=model,
        loss_fn=loss_fn,
        fixed_image_batch=x,
        fixed_label_batch=y,
        config=MicroOverfitConfigV2(enabled=False),
        device=torch.device("cpu"),
    )
    assert skipped["skipped"] is True

    cfg = MicroOverfitConfigV2(
        enabled=True,
        n_steps=18,
        lr=1.5e-2,
        weight_decay=0.0,
        min_relative_loss_drop=0.25,
        min_nonempty_dice_gain=0.15,
        use_amp=False,
    )
    res = run_micro_overfit_v2(
        model=model,
        loss_fn=loss_fn,
        fixed_image_batch=x,
        fixed_label_batch=y,
        config=cfg,
        device=torch.device("cpu"),
    )
    assert res["skipped"] is False
    assert res["all_steps_finite"] is True
    assert res["n_steps_completed"] == 18
    assert res["final_loss"] < res["initial_loss"]
    assert res["predeclared_criteria_met"] is True
    assert res["best_nonempty_target_dice"] > res["initial_nonempty_target_dice"]

    curve_png = Path(plot_micro_overfit_curves_v2(res, tmp_path / "curves.png"))
    assert curve_png.exists() and curve_png.stat().st_size > 1000

    ov_png = Path(
        plot_prediction_vs_reference_v2(
            x[0, 1].numpy(),
            y[0, 0].numpy(),
            res["final_pred_labels"][0, 0].numpy(),
            tmp_path / "overlay.png",
            title="Synthetic Patch Overlay",
        )
    )
    assert ov_png.exists() and ov_png.stat().st_size > 1000


def test_checkpoint_save_load_resume_equivalence_and_manifest_guard(tmp_path: Path) -> None:
    """Checkpoint resume matches uninterrupted reference step and rejects manifest hash mismatch."""
    seed_everything_v2(2026)
    cfg = _tiny_smoke_config()
    loss_fn = SoftmaxDiceCELossV2(DiceCELossConfigV2())
    x, y = _make_synthetic_batch(shape=(32, 32, 32), batch_size=1, seed=2026)

    def make_model():
        return build_attention_unet_v2(cfg)

    def make_opt(m):
        return torch.optim.AdamW(m.parameters(), lr=2e-3)

    def make_sched(o):
        return torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=20)

    live_model = make_model()
    live_opt = make_opt(live_model)
    live_sched = make_sched(live_opt)

    # Warm up optimizer moments for 2 steps so AdamW buffers are non-empty
    for _ in range(2):
        live_model.train()
        live_opt.zero_grad(set_to_none=True)
        loss = loss_fn(live_model(x), y)
        loss.backward()
        live_opt.step()
        live_sched.step()

    dummy_cases = [
        {"case_id": "BraTS-GLI-02524-105", "patient_id": "BraTS-GLI-02524"},
        {"case_id": "BraTS-GLI-02205-101", "patient_id": "BraTS-GLI-02205"},
    ]
    sampler = PatientBalancedScanSamplerV2(
        dummy_cases, PatientBalancedSamplerConfigV2(base_seed=2026, samples_per_epoch=4)
    )
    sampler.set_epoch(3)

    manifest = load_verified_manifest_v2(DEFAULT_MANIFEST_PATH)
    ckpt_path = tmp_path / "resume_test.pt"

    res = verify_checkpoint_resume_equivalence_v2(
        checkpoint_path=ckpt_path,
        model_factory=make_model,
        optimizer_factory=make_opt,
        scheduler_factory=make_sched,
        loss_fn=loss_fn,
        live_model=live_model,
        live_optimizer=live_opt,
        live_scheduler=live_sched,
        live_scaler=None,
        live_sampler=sampler,
        batch_image=x,
        batch_label=y,
        step=2,
        epoch=3,
        seed=2026,
        manifest_id=manifest["manifest_id"],
        manifest_structure_sha256=manifest["manifest_structure_sha256"],
        config={"model": cfg.to_dict()},
        device=torch.device("cpu"),
        use_amp=False,
    )
    assert res["all_passed"] is True
    assert res["verification_scope"] == "fixed_batch_next_update_and_sampler_epoch_only"
    assert res["mid_epoch_dataloader_cursor_verified"] is False
    assert isinstance(res["combined_source_sha256"], str) and len(res["combined_source_sha256"]) == 64
    assert res["max_abs_diff_eval_logits_before"] <= 1e-5
    assert res["abs_diff_next_step_loss"] <= 1e-5
    assert res["max_abs_diff_params_after_next_step"] <= 1e-4
    assert res["max_abs_diff_logits_after_next_step"] <= 1e-4
    assert res["rng_state_exact_match"] is True
    assert res["sampler_epoch_restored"] is True
    assert res["saved_step"] == 2 and res["saved_epoch"] == 3
    assert res["manifest_structure_sha256"] == manifest["manifest_structure_sha256"]

    # Tampered manifest hash guard
    fresh = make_model()
    with pytest.raises(ValueError, match="manifest_structure_sha256"):
        load_checkpoint_v2(ckpt_path, model=fresh, expected_manifest_sha256="0" * 64)


@pytest.mark.parametrize("blend_mode", ["gaussian", "constant"])
def test_sliding_window_infer_v2_coverage_eval_mode_and_blending(blend_mode: str) -> None:
    """Sliding-window inference enforces eval(), guarantees 100% coverage, blends overlaps, and restores mode."""
    model = build_attention_unet_v2(_tiny_smoke_config(), seed=55)
    model.train()  # intentionally pass in train mode to prove eval() is enforced & restored

    vol = np.random.default_rng(55).normal(0.0, 1.0, size=(4, 48, 56, 44)).astype(np.float32)
    sw_cfg = SlidingWindowConfigV2(
        roi_size=(32, 32, 32), overlap=0.5, blend_mode=blend_mode, sw_batch_size=2, use_amp=False
    )
    res = sliding_window_infer_v2(model, vol, config=sw_cfg, device=torch.device("cpu"))

    assert res["eval_mode_enforced"] is True
    assert model.training is True  # caller mode restored
    assert res["min_voxel_coverage"] >= 1
    assert res["max_voxel_coverage"] >= 2
    assert res["n_windows"] == 12  # 2 x 3 x 2 grid for (48, 56, 44) with roi=32, overlap=0.5 (stride=16)
    assert tuple(res["logits"].shape) == (1, 5, 48, 56, 44)
    assert res["pred_labels_pp"].shape == (1, 48, 56, 44)
    assert res["pred_labels_pp"].dtype == np.uint8
    assert set(res["unique_pred_labels"]).issubset({0, 1, 2, 3, 4})

    # Also test volume smaller than roi_size (auto-pad and unpad cleanly)
    small_vol = np.zeros((4, 24, 20, 28), dtype=np.float32)
    res_small = sliding_window_infer_v2(model, small_vol, config=sw_cfg, device=torch.device("cpu"))
    assert res_small["pred_labels_pp"].shape == (1, 24, 20, 28)
    assert res_small["min_voxel_coverage"] == 1


def test_predict_case_to_native_v2_strictly_image_only_and_restores_geometry(tmp_path: Path) -> None:
    """predict_case_to_native_v2 runs strictly without seg, restores exact native NIfTI geometry, and scores post-hoc."""
    shape = (48, 52, 44)
    # LPS-like affine matching BraTS convention
    affine = np.array(
        [
            [-1.0, 0.0, 0.0, 24.0],
            [0.0, -1.0, 0.0, 26.0],
            [0.0, 0.0, 1.0, -22.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    rng = np.random.default_rng(99)
    case_dir = tmp_path / "BraTS-GLI-99999-100"
    case_dir.mkdir(parents=True)
    image_only_paths = {}
    for mod in MODALITY_ORDER_V2:
        vol = np.zeros(shape, dtype=np.float32)
        vol[8:40, 8:44, 8:36] = rng.uniform(50.0, 200.0, size=(32, 36, 28)).astype(np.float32)
        p = case_dir / f"BraTS-GLI-99999-100-{mod}.nii.gz"
        nib.save(nib.Nifti1Image(vol, affine), str(p))
        image_only_paths[mod] = p
    # Notice: NO "seg" key is passed to predict_case_to_native_v2!

    model = build_attention_unet_v2(_tiny_smoke_config(), seed=99)
    out_nii_path = tmp_path / "pred_native.nii.gz"
    res = predict_case_to_native_v2(
        model,
        image_only_paths,
        case_id="BraTS-GLI-99999-100",
        sw_config=SlidingWindowConfigV2(roi_size=(32, 32, 32), overlap=0.5, blend_mode="gaussian"),
        device=torch.device("cpu"),
        save_native_nifti_path=out_nii_path,
    )
    assert res["image_only_inference"] is True
    assert out_nii_path.exists()
    geo = res["native_geometry_verified"]
    assert geo["shape"] == list(shape)
    assert geo["matches_input_shape"] is True
    assert geo["matches_input_axcodes"] is True
    assert geo["axcodes"] == "LPS"
    assert geo["affine_max_diff"] <= 1e-5
    assert set(geo["unique_labels"]).issubset({0, 1, 2, 3, 4})

    # Post-hoc scoring strictly AFTER native restoration
    ref_seg = np.zeros(shape, dtype=np.uint8)
    ref_seg[16:28, 16:28, 16:26] = 3
    ref_seg[12:32, 12:32, 12:30][ref_seg[12:32, 12:32, 12:30] == 0] = 2
    seg_path = case_dir / "BraTS-GLI-99999-100-seg.nii.gz"
    nib.save(nib.Nifti1Image(ref_seg, affine), str(seg_path))
    score = score_native_prediction_against_reference_v2(
        res["pred_labels_native"],
        seg_path,
        case_id="BraTS-GLI-99999-100",
        patient_id="BraTS-GLI-99999",
    )
    assert score["case_id"] == "BraTS-GLI-99999-100"
    assert set(score["primary_regions"].keys()) == {"ET", "TC", "WT", "RC"}
    assert set(score["auxiliary_regions"].keys()) == {"NETC", "SNFH"}


def test_private_archive_extraction_and_path_traversal_guard(tmp_path: Path) -> None:
    """Private archive helper extracts nested case folders safely and blocks zip-slip path traversal."""
    good_zip = tmp_path / "good.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("nested_root/BraTS-GLI-02524-105/dummy.txt", "ok")
    resolved = extract_private_archive_to_local_v2(
        good_zip, tmp_path / "extracted", expected_case_ids=["BraTS-GLI-02524-105"]
    )
    assert (resolved / "BraTS-GLI-02524-105" / "dummy.txt").exists()

    bad_zip = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.txt", "malicious")
    with pytest.raises(ValueError, match="path traversal"):
        extract_private_archive_to_local_v2(
            bad_zip, tmp_path / "extracted_bad", expected_case_ids=["BraTS-GLI-02524-105"]
        )


def test_smoke_case_guards_and_real_fold0_train_checksums() -> None:
    """Smoke-case validation enforces <=2 Fold 0 train patients, rejects val/test, and verifies real checksums."""
    assert DATASET_DOWNLOAD_PROVENANCE == "PENDING_USER_KAGGLE_LINK"
    env = detect_runtime_environment_v2(REPO_ROOT)
    assert env["dataset_download_provenance"] == "PENDING_USER_KAGGLE_LINK"

    manifest = load_verified_manifest_v2(DEFAULT_MANIFEST_PATH)
    fold0 = manifest["folds"][0]
    val_case = fold0["val_cases"][0]
    test_case = fold0["test_cases"][0]

    # Guard: >2 patients rejected even before reading NIfTIs
    three_train_cases = []
    seen_pts = set()
    for c in fold0["train_cases"]:
        pt = c.rsplit("-", 1)[0]
        if pt not in seen_pts:
            seen_pts.add(pt)
            three_train_cases.append(c)
        if len(three_train_cases) == 3:
            break
    if LOCAL_BRATS_DIR.exists():
        with pytest.raises(ValueError, match="restricted to 1–2 Fold 0 training patients"):
            prepare_and_validate_smoke_cases_v2(LOCAL_BRATS_DIR, case_ids=three_train_cases)

        # Guard: Fold 0 val and test cases MUST be rejected
        with pytest.raises(ValueError):
            prepare_and_validate_smoke_cases_v2(LOCAL_BRATS_DIR, case_ids=[val_case], verify_checksums=False)
        with pytest.raises(ValueError):
            prepare_and_validate_smoke_cases_v2(LOCAL_BRATS_DIR, case_ids=[test_case], verify_checksums=False)

        # Positive test on real pinned Fold 0 train examinations with exact SHA-256 verification
        prep = prepare_and_validate_smoke_cases_v2(
            LOCAL_BRATS_DIR,
            case_ids=tuple(SMOKE_TEST_CASE_SPECS_V2.keys()),
            verify_checksums=True,
        )
        assert prep["fold"] == 0
        assert prep["partition"] == "train"
        assert prep["n_patients"] == 2
        assert prep["n_cases"] == 2
        for rep in prep["case_reports"]:
            assert rep["modalities_aligned"] is True
            assert rep["image_label_aligned"] is True
            for sfx in (*MODALITY_ORDER_V2, "seg"):
                assert rep["checksums"][sfx]["matched"] is True


def test_stale_kernel_detection_and_fresh_kernel_verification(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stale penalty, legacy renamed keys, or external module paths raise StaleKernelError; fresh kernel passes."""
    # 1. Live fresh runtime check passes
    live = verify_notebook_runtime_v2(
        REPO_ROOT,
        check_metrics_api=True,
        check_losses_api=True,
        expected_hd95_penalty_mm=EXPECTED_HD95_PENALTY_MM_V2,
    )
    assert live["kernel_verified"] is True
    assert live["sys_executable"] == sys.executable
    assert live["metrics_api_check"]["default_hd95_penalty_mm"] == 337.0
    for mod_path in live["imported_module_paths"].values():
        assert Path(mod_path).resolve().is_relative_to(REPO_ROOT.resolve())

    # 2. Stale module with legacy 374.0 mm HD95 penalty fails fast with Restart instruction
    import src.cranovision.training.metrics_v2 as real_metrics

    stale_penalty_mod = types.SimpleNamespace(
        DEFAULT_HD95_PENALTY_MM=374.0,
        evaluate_case_v2=real_metrics.evaluate_case_v2,
        aggregate_cohort_metrics_v2=real_metrics.aggregate_cohort_metrics_v2,
        __file__=real_metrics.__file__,
    )
    with pytest.raises(StaleKernelError, match="Restart"):
        verify_metrics_module_api_v2(stale_penalty_mod, expected_hd95_penalty_mm=337.0)

    # 3. Stale module returning legacy 'present_ref_detection_rate' instead of 'nonempty_pred_rate_on_present_ref'
    def _stale_agg(cases, **kwargs):
        return {
            "primary_regions": {
                "ET": {"state_counts": {"present_ref_detection_rate": 1.0}}
            }
        }

    stale_key_mod = types.SimpleNamespace(
        DEFAULT_HD95_PENALTY_MM=337.0,
        evaluate_case_v2=real_metrics.evaluate_case_v2,
        aggregate_cohort_metrics_v2=_stale_agg,
        __file__=real_metrics.__file__,
    )
    with pytest.raises(StaleKernelError, match="nonempty_pred_rate_on_present_ref"):
        verify_metrics_module_api_v2(stale_key_mod, expected_hd95_penalty_mm=337.0)

    # 4. Module imported from outside repo_root fails fast
    external_file = tmp_path / "external_stale_mod.py"
    external_file.write_text("X = 1\n", encoding="utf-8")
    fake_ext_mod = types.ModuleType("fake_external_mod")
    fake_ext_mod.__file__ = str(external_file)
    monkeypatch.setitem(sys.modules, "fake_external_mod", fake_ext_mod)
    with pytest.raises(StaleKernelError, match="outside repo_root"):
        verify_notebook_runtime_v2(
            REPO_ROOT,
            check_metrics_api=False,
            modules_to_inspect=["fake_external_mod"],
        )

    # 5. Fresh Python subprocess kernel executes runtime check cleanly
    cmd = [
        sys.executable,
        "-c",
        (
            f"import sys; sys.path.insert(0, {str(REPO_ROOT)!r}); "
            "from pathlib import Path; "
            "from src.cranovision.training.runtime_checks_v2 import verify_notebook_runtime_v2; "
            f"res = verify_notebook_runtime_v2(Path({str(REPO_ROOT)!r}), check_metrics_api=True, check_losses_api=True); "
            "assert res['kernel_verified'] is True; "
            "assert res['metrics_api_check']['default_hd95_penalty_mm'] == 337.0; "
            "print('FRESH_KERNEL_OK')"
        ),
    ]
    out = subprocess.check_output(cmd, text=True, timeout=60)
    assert "FRESH_KERNEL_OK" in out


def test_cloud_commit_pin_required_and_git_source_provenance() -> None:
    """Cloud runtimes require explicit hex PINNED_COMMIT_SHA; provenance records dirty status & source SHA-256s."""
    with pytest.raises(ValueError, match="PINNED_COMMIT_SHA"):
        validate_cloud_commit_pin_v2("colab", None)
    with pytest.raises(ValueError, match="PINNED_COMMIT_SHA"):
        validate_cloud_commit_pin_v2("kaggle", "")
    with pytest.raises(ValueError, match="PINNED_COMMIT_SHA"):
        validate_cloud_commit_pin_v2("colab", "main")
    with pytest.raises(RuntimeError, match="does not match"):
        validate_cloud_commit_pin_v2("colab", "abec6dc7", actual_commit_sha="00000000deadbeef")

    ok_cloud = validate_cloud_commit_pin_v2(
        "kaggle", "abec6dc7", actual_commit_sha="abec6dc74643a7f0864b417ff43c696d19869ccf"
    )
    assert ok_cloud["pin_required"] is True
    assert ok_cloud["commit_pin_verified"] is True

    ok_local = validate_cloud_commit_pin_v2("local", None)
    assert ok_local["pin_required"] is False
    assert ok_local["commit_pin_verified"] is True

    prov = get_git_provenance_v2(REPO_ROOT)
    assert isinstance(prov["git_is_dirty"], bool)
    assert isinstance(prov["dirty_tracked_files"], list)
    assert isinstance(prov["untracked_files"], list)
    assert isinstance(prov["dirty_or_untracked_in_src_or_tests"], list)
    assert len(prov["combined_source_sha256"]) == 64
    for rel in V2_PROVENANCE_SOURCE_FILES:
        fp = prov["source_fingerprints"][rel]
        assert isinstance(fp, str) and len(fp) == 64


def test_micro_overfit_consistent_final_state_and_nonfinite_handling(tmp_path: Path) -> None:
    """Final reported loss, Dice, and prediction match the exact final eval() model state; NaN/empty handled safely."""
    model = build_attention_unet_v2(_tiny_smoke_config(), seed=314)
    loss_fn = SoftmaxDiceCELossV2(DiceCELossConfigV2())
    x, y = _make_synthetic_batch(shape=(32, 32, 32), batch_size=1, seed=314)

    res = run_micro_overfit_v2(
        model=model,
        loss_fn=loss_fn,
        fixed_image_batch=x,
        fixed_label_batch=y,
        config=MicroOverfitConfigV2(
            enabled=True, n_steps=5, lr=1e-2, min_relative_loss_drop=0.0, min_nonempty_dice_gain=0.0
        ),
        device=torch.device("cpu"),
    )
    assert res["all_steps_finite"] is True
    assert res["final_state_evaluated"] is True
    assert res["history"][0]["step"] == 0
    assert res["history"][-1]["step"] == 5

    # Independent re-evaluation of the returned final model state must match identically
    model.eval()
    with torch.no_grad():
        logits_check = model(x)
        loss_check = float(loss_fn(logits_check, y).item())
        pred_check = logits_to_labels_v2(logits_check).cpu()
        dice_check, _ = _mean_nonempty_target_dice(pred_check, y)

    assert abs(loss_check - res["final_loss"]) <= 1e-6
    assert torch.equal(pred_check, res["final_pred_labels"])
    assert abs(round(dice_check, 4) - res["final_nonempty_target_dice"]) <= 1e-4

    # Non-finite input / step-0 failure must NOT raise IndexError
    x_nan = x.clone()
    x_nan[0, 0, 0, 0, 0] = float("nan")
    nan_res = run_micro_overfit_v2(
        model=build_attention_unet_v2(_tiny_smoke_config(), seed=314),
        loss_fn=loss_fn,
        fixed_image_batch=x_nan,
        fixed_label_batch=y,
        config=MicroOverfitConfigV2(enabled=True, n_steps=5),
        device=torch.device("cpu"),
    )
    assert nan_res["all_steps_finite"] is False
    assert nan_res["n_steps_completed"] == 0
    assert nan_res["history"] == []
    assert nan_res["predeclared_criteria_met"] is False
    assert nan_res["final_state_evaluated"] is False
    assert nan_res["final_pred_labels"] is None
    assert nan_res["failure_reason"] is not None

    with pytest.raises(ValueError, match="empty"):
        plot_micro_overfit_curves_v2(nan_res, tmp_path / "should_not_exist.png")


def test_smoke_acceptance_deliberately_failing_criteria_and_skipped_checks() -> None:
    """Overall PASS requires every enabled check (incl. micro-overfit criteria); skipped checks listed separately."""
    passing_single = {"all_passed": True}
    passing_resume = {"all_passed": True, "verification_scope": "fixed_batch_next_update_and_sampler_epoch_only"}
    passing_sw = {
        "image_only_inference": True,
        "sliding_window_stats": {"eval_mode_enforced": True, "min_voxel_coverage": 1},
        "native_geometry_verified": {
            "matches_input_shape": True,
            "matches_input_axcodes": True,
            "affine_max_diff": 0.0,
        },
    }

    # 1. Deliberately impossible micro-overfit criteria MUST cause overall FAIL
    model = build_attention_unet_v2(_tiny_smoke_config(), seed=404)
    loss_fn = SoftmaxDiceCELossV2(DiceCELossConfigV2())
    x, y = _make_synthetic_batch(shape=(32, 32, 32), batch_size=1, seed=404)
    failing_overfit = run_micro_overfit_v2(
        model=model,
        loss_fn=loss_fn,
        fixed_image_batch=x,
        fixed_label_batch=y,
        config=MicroOverfitConfigV2(
            enabled=True,
            n_steps=2,
            lr=1e-4,
            min_relative_loss_drop=0.99,
            min_nonempty_dice_gain=0.99,
        ),
        device=torch.device("cpu"),
    )
    assert failing_overfit["skipped"] is False
    assert failing_overfit["predeclared_criteria_met"] is False

    acc_fail = evaluate_smoke_test_acceptance_v2(
        data_validation_passed=True,
        single_batch_result=passing_single,
        checkpoint_resume_result=passing_resume,
        sliding_window_result=passing_sw,
        micro_overfit_result=failing_overfit,
    )
    assert acc_fail["overall_passed"] is False
    assert acc_fail["overall_status"] == "FAIL"
    assert acc_fail["failed_checks"] == ["micro_overfit"]
    assert "micro_overfit" not in acc_fail["passed_checks"]
    assert acc_fail["skipped_checks"] == []

    # 2. Explicitly skipped micro-overfit -> overall PASS with micro_overfit in skipped_checks ONLY
    skipped_overfit = run_micro_overfit_v2(
        model=model,
        loss_fn=loss_fn,
        fixed_image_batch=x,
        fixed_label_batch=y,
        config=MicroOverfitConfigV2(enabled=False),
        device=torch.device("cpu"),
    )
    acc_skip = evaluate_smoke_test_acceptance_v2(
        data_validation_passed=True,
        single_batch_result=passing_single,
        checkpoint_resume_result=passing_resume,
        sliding_window_result=passing_sw,
        micro_overfit_result=skipped_overfit,
    )
    assert acc_skip["overall_passed"] is True
    assert acc_skip["overall_status"] == "PASS"
    assert acc_skip["failed_checks"] == []
    assert acc_skip["skipped_checks"] == ["micro_overfit"]
    assert "micro_overfit" not in acc_skip["passed_checks"]

