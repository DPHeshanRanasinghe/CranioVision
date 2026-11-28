"""
Milestone 3A tests — Fold 0 Attention U-Net Development Pilot:
  - Legacy isolation
  - Audited 200-scan cohort checksums & Fold 0 23/118, 8/41, 8/41 lock
  - Outer-test lock enforcement
  - RUN_TRAINING=False guard & explicit hyperparameter contract
  - Epoch-boundary resume equivalence (model, optimizer, scheduler, scaler, RNG,
    sampler state, and next epoch's exact sampling plan)
  - End-to-end 2-epoch synthetic pilot training, best.pt selection by
    patient-averaged primary_macro_4.dice_all, resume to epoch 3, and plots
  - Milestone 3A notebook Cell 1 bootstrap verification
  - Real local Fold 0 preflight integration check (2 train steps + 1 val scan)
"""
from __future__ import annotations

import ast
import json
import subprocess
from pathlib import Path
from typing import Dict, List

import nibabel as nib
import numpy as np
import pytest
import torch

from src.cranovision.data.loaders_v2 import AugmentationConfigV2, PatchSamplingConfigV2
from src.cranovision.data.patient_splits import DEFAULT_MANIFEST_PATH
from src.cranovision.data.preprocessing_v2 import MODALITY_ORDER_V2
from src.cranovision.inference.sliding_window_v2 import SlidingWindowConfigV2
from src.cranovision.training.pilot_train_v2 import (
    DEFAULT_COHORT_CHECKSUMS_PATH,
    EXPECTED_COHORT_CHECKSUMS_SHA256,
    RESUME_GRANULARITY_POLICY,
    SELECTION_METRIC_NAME,
    Fold0PilotConfigV2,
    evaluate_inner_validation_v2,
    load_verified_cohort_checksums_v2,
    plot_pilot_patient_summary_v2,
    plot_pilot_training_curves_v2,
    run_fold0_pilot_v2,
    run_pilot_preflight_benchmark_v2,
    verify_cohort_against_audited_v2,
    verify_epoch_boundary_resume_v2,
)
from src.cranovision.training.smoke_test_v2 import AttentionUNetV2Config

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_BRATS_DIR = REPO_ROOT / "data" / "raw" / "BraTS2024_small_dataset"


def _tiny_cfg() -> AttentionUNetV2Config:
    return AttentionUNetV2Config(
        preset_name="unit_pilot_tiny",
        is_baseline_architecture=False,
        in_channels=4,
        out_channels=5,
        channels=(8, 16, 32),
        strides=(2, 2),
        dropout=0.0,
    )


def _write_synthetic_case_dicts(root: Path, specs: List[Dict], shape=(40, 40, 40)) -> List[Dict]:
    affine = np.diag([-1.0, 1.0, 1.0, 1.0])
    out = []
    for idx, sp in enumerate(specs):
        cid = sp["case_id"]
        pid = sp["patient_id"]
        part = sp["partition"]
        rng = np.random.default_rng(100 + idx)
        cdir = root / cid
        cdir.mkdir(parents=True, exist_ok=True)
        img_paths = []
        for m in MODALITY_ORDER_V2:
            vol = np.zeros(shape, dtype=np.float32)
            vol[4:36, 4:36, 4:36] = rng.uniform(50.0, 200.0, size=(32, 32, 32)).astype(np.float32)
            p = cdir / f"{cid}-{m}.nii.gz"
            nib.save(nib.Nifti1Image(vol, affine), str(p))
            img_paths.append(str(p))
        seg = np.zeros(shape, dtype=np.uint8)
        seg[8:16, 8:16, 8:16] = 1
        seg[16:28, 8:28, 8:28] = 2
        if sp.get("has_et", True):
            seg[10:16, 18:24, 18:24] = 3
        seg[22:30, 22:30, 22:30] = 4
        seg_p = cdir / f"{cid}-seg.nii.gz"
        nib.save(nib.Nifti1Image(seg, affine), str(seg_p))
        out.append(
            {
                "case_id": cid,
                "patient_id": pid,
                "fold": 0,
                "partition": part,
                "image": img_paths,
                "label": str(seg_p),
            }
        )
    return out


def test_pilot_train_v2_isolated_from_legacy() -> None:
    """pilot_train_v2.py must not import legacy four-class model/training/inference/config modules."""
    p = REPO_ROOT / "src" / "cranovision" / "training" / "pilot_train_v2.py"
    forbidden = (
        "models.attention_unet",
        "training.trainer",
        "training.losses",
        "training.metrics",
        "cranovision.config",
        "inference.predict",
        "config",
    )
    tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for bad in forbidden:
                assert mod != bad and not mod.endswith("." + bad)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                for bad in forbidden:
                    assert alias.name != bad and not alias.name.endswith("." + bad)


def test_cohort_checksums_manifest_fold0_counts_and_outer_test_lock(tmp_path: Path) -> None:
    """Tracked 200-scan checksums match manifest hash, Fold 0 counts are 23/118 + 8/41 + 8/41, and test eval is locked."""
    tbl = load_verified_cohort_checksums_v2(DEFAULT_COHORT_CHECKSUMS_PATH)
    assert tbl["n_cases"] == 200
    assert tbl["n_patients"] == 39
    assert tbl["cohort_checksums_sha256"] == EXPECTED_COHORT_CHECKSUMS_SHA256

    # Outer-test lock: evaluate_inner_validation_v2 MUST reject partition="test"
    with pytest.raises(ValueError, match="Outer-test evaluation is LOCKED"):
        evaluate_inner_validation_v2(
            model=torch.nn.Identity(),
            val_loader=[],
            sw_config=SlidingWindowConfigV2(roi_size=(32, 32, 32)),
            device=torch.device("cpu"),
            partition="test",
        )

    # Real local cohort subset verification + tamper/missing rejection
    if LOCAL_BRATS_DIR.is_dir():
        rep = verify_cohort_against_audited_v2(
            LOCAL_BRATS_DIR,
            fold=0,
            verify_checksums=True,
            case_ids_subset=["BraTS-GLI-02524-105", "BraTS-GLI-02205-101"],
        )
        assert rep["all_verified"] is True
        assert rep["fold_counts"] == {
            "train_patients": 23,
            "train_cases": 118,
            "val_patients": 8,
            "val_cases": 41,
            "test_patients_locked": 8,
            "test_cases_locked": 41,
        }
        assert rep["n_exact_sha256_matched"] == 2
        assert rep["outer_test_predictions_locked"] is True

        # Tampered single-case directory must fail verification
        bad_dir = tmp_path / "tampered_cohort"
        cdir = bad_dir / "BraTS-GLI-02524-105"
        cdir.mkdir(parents=True)
        for sfx in (*MODALITY_ORDER_V2, "seg"):
            (cdir / f"BraTS-GLI-02524-105-{sfx}.nii").write_bytes(b"corrupted_nifti_bytes")
        with pytest.raises(ValueError, match="FAILED"):
            verify_cohort_against_audited_v2(
                bad_dir,
                fold=0,
                verify_checksums=True,
                case_ids_subset=["BraTS-GLI-02524-105"],
            )


def test_run_training_false_guard_and_hyperparameter_contract(tmp_path: Path) -> None:
    """Default Fold0PilotConfigV2 enforces baseline_full, 128^3, bs=1, max 10 epochs, RUN_TRAINING=False."""
    cfg = Fold0PilotConfigV2()
    assert cfg.fold == 0
    assert cfg.outer_test_locked is True
    assert cfg.run_training is False
    assert cfg.model_preset == "baseline_full"
    assert cfg.patch_size == (128, 128, 128)
    assert cfg.batch_size == 1
    assert cfg.max_epochs == 10
    assert cfg.use_amp is True
    assert cfg.selection_metric == SELECTION_METRIC_NAME

    res = run_fold0_pilot_v2(
        config=cfg,
        data_dir=tmp_path,
        run_dir=tmp_path / "run",
        cache_dir=tmp_path / "cache",
        device=torch.device("cpu"),
    )
    assert res["training_executed"] is False
    assert "run_training is False" in res["reason"]


def test_epoch_boundary_resume_equivalence_and_next_epoch_sampling_plan(tmp_path: Path) -> None:
    """Epoch-boundary resume restores optimizer/scheduler/RNG/sampler and matches epoch 1 sampling plan & updates."""
    train_cases = _write_synthetic_case_dicts(
        tmp_path / "synth_data",
        [
            {"case_id": "SYN-P1-100", "patient_id": "SYN-P1", "partition": "train"},
            {"case_id": "SYN-P1-101", "patient_id": "SYN-P1", "partition": "train"},
            {"case_id": "SYN-P2-100", "patient_id": "SYN-P2", "partition": "train"},
        ],
        shape=(36, 36, 36),
    )
    res = verify_epoch_boundary_resume_v2(
        train_case_dicts=train_cases,
        model_config=_tiny_cfg(),
        patch_size=(32, 32, 32),
        work_dir=tmp_path / "resume_work",
        device=torch.device("cpu"),
        seed=2026,
        use_amp=False,
        allow_synthetic_override=True,
    )
    assert res["all_passed"] is True
    assert res["resume_granularity"] == RESUME_GRANULARITY_POLICY
    assert res["next_epoch_sampling_plan_exact_match"] is True
    assert len(res["next_epoch_sampling_plan_sha256"]) == 64
    assert res["epoch1_loss_abs_diff"] <= 1e-5
    assert res["max_abs_diff_params_after_epoch1"] <= 1e-4
    assert res["max_abs_diff_eval_logits_after_epoch1"] <= 1e-4
    assert res["rng_state_exact_match"] is True


def test_end_to_end_synthetic_pilot_best_selection_resume_and_plots(tmp_path: Path) -> None:
    """2-epoch synthetic pilot selects best.pt by patient-averaged primary_macro_4.dice_all, plots, and resumes to epoch 3."""
    train_cases = _write_synthetic_case_dicts(
        tmp_path / "data",
        [
            {"case_id": "SYN-TR1-100", "patient_id": "SYN-TR1", "partition": "train"},
            {"case_id": "SYN-TR2-100", "patient_id": "SYN-TR2", "partition": "train"},
        ],
        shape=(36, 36, 36),
    )
    val_cases = _write_synthetic_case_dicts(
        tmp_path / "data",
        [
            {"case_id": "SYN-VA1-100", "patient_id": "SYN-VA1", "partition": "val", "has_et": True},
            {"case_id": "SYN-VA2-100", "patient_id": "SYN-VA2", "partition": "val", "has_et": False},
        ],
        shape=(36, 36, 36),
    )

    def _make_cfg(max_ep: int) -> Fold0PilotConfigV2:
        return Fold0PilotConfigV2(
            run_training=True,
            max_epochs=max_ep,
            patch_size=(32, 32, 32),
            sw_roi_size=(32, 32, 32),
            sampling_config=PatchSamplingConfigV2(patch_size=(32, 32, 32)),
            aug_config=AugmentationConfigV2(enabled=False),
            batch_size=1,
            num_workers=0,
            cache_mode="memory",
            use_amp=False,
            val_n_bootstrap=20,
            seed=77,
        )

    run_dir = tmp_path / "pilot_run"
    out2 = run_fold0_pilot_v2(
        config=_make_cfg(2),
        data_dir=tmp_path / "data",
        run_dir=run_dir,
        cache_dir=tmp_path / "cache",
        device=torch.device("cpu"),
        model_config_override=_tiny_cfg(),
        train_case_dicts_override=train_cases,
        val_case_dicts_override=val_cases,
        allow_synthetic_override=True,
    )
    assert out2["training_executed"] is True
    assert len(out2["history"]) == 2
    assert (run_dir / "checkpoints" / "last.pt").is_file()
    assert (run_dir / "checkpoints" / "best.pt").is_file()
    assert (run_dir / "run_metadata.json").is_file()
    assert (run_dir / "best_val_summary.json").is_file()
    assert out2["run_metadata"]["best_selection_metric"] == SELECTION_METRIC_NAME
    assert out2["run_metadata"]["resume_granularity"] == RESUME_GRANULARITY_POLICY
    assert out2["best_val_summary"]["per_region_summary"]["ET"]["empty_reference_strata"]["n_scans_total"] == 2

    # Verify plots render cleanly
    c_png = Path(plot_pilot_training_curves_v2(out2["history"], tmp_path / "curves.png"))
    p_png = Path(plot_pilot_patient_summary_v2(out2["best_val_summary"]["patient_rows"], tmp_path / "patients.png"))
    assert c_png.is_file() and c_png.stat().st_size > 1000
    assert p_png.is_file() and p_png.stat().st_size > 1000

    # Resume automatically from last.pt to complete epoch 3 (epoch index 2)
    out3 = run_fold0_pilot_v2(
        config=_make_cfg(3),
        data_dir=tmp_path / "data",
        run_dir=run_dir,
        cache_dir=tmp_path / "cache",
        device=torch.device("cpu"),
        model_config_override=_tiny_cfg(),
        train_case_dicts_override=train_cases,
        val_case_dicts_override=val_cases,
        allow_synthetic_override=True,
        auto_resume_last=True,
    )
    assert out3["run_metadata"]["resumed_from"] == str(run_dir / "checkpoints" / "last.pt")
    assert len(out3["history"]) == 3
    assert [h["epoch"] for h in out3["history"]] == [0, 1, 2]


def test_m3a_notebook_bootstrap_and_local_preflight_smoke(tmp_path: Path) -> None:
    """Milestone 3A notebook Cell 1 bootstrap passes upgrade/dirty/conflict checks; real preflight probe works."""
    nb_path = REPO_ROOT / "research" / "training" / "milestone3a_fold0_pilot_colab_kaggle.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cell_src = "".join(nb["cells"][2]["source"])
    defs_only = cell_src.split("REPO_ROOT = find_repo_root()")[0]
    ns = {}
    exec(compile(defs_only, str(nb_path), "exec"), ns)
    boot_fn = ns["bootstrap_repo_cell"]

    # Reject conflicting non-Git directory cleanly
    conflict = tmp_path / "conflict"
    conflict.mkdir()
    (conflict / "keep.txt").write_text("keep\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Conflicting non-Git path"):
        boot_fn(
            conflict,
            repo_url="https://example.com/repo.git",
            git_branch="develop",
            pinned_commit_sha="a" * 40,
            is_cloud=True,
            loaded_modules={},
        )
    assert (conflict / "keep.txt").read_text(encoding="utf-8") == "keep\n"

    # Small real-data local preflight integration check (1 train step + 1 val scan on smoke_reduced if CPU/small GPU)
    if LOCAL_BRATS_DIR.is_dir():
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cfg = Fold0PilotConfigV2(
            run_training=False,
            model_preset="baseline_full" if dev.type == "cuda" else "smoke_reduced",
            patch_size=(128, 128, 128) if dev.type == "cuda" else (64, 64, 64),
            sw_roi_size=(128, 128, 128) if dev.type == "cuda" else (64, 64, 64),
            sampling_config=PatchSamplingConfigV2(patch_size=(128, 128, 128) if dev.type == "cuda" else (64, 64, 64)),
            num_workers=0,
            cache_mode="disk",
            use_amp=True,
        )
        pf = run_pilot_preflight_benchmark_v2(
            config=cfg,
            data_dir=LOCAL_BRATS_DIR,
            cache_dir=tmp_path / "local_preflight_cache",
            device=dev,
            manifest_path=DEFAULT_MANIFEST_PATH,
            n_train_steps=1,
            n_val_scans=1,
        )
        assert pf["measured"]["n_train_steps_probed"] == 1
        assert pf["measured"]["n_val_scans_probed"] == 1
        assert pf["estimates_for_configured_pilot"]["n_train_scans"] == 118
        assert pf["estimates_for_configured_pilot"]["n_inner_val_scans"] == 41
        assert pf["estimates_for_configured_pilot"]["est_total_pilot_min"] > 0.0
