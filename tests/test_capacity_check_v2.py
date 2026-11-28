"""
Milestone 2C.3 tests — Isolated Full-Size Attention U-Net (baseline_full)
Capacity Check, Memory Release, Gated bs=2, Honest OOM Reporting, and
Immutable Prior Colab Evidence Verification (v2).
"""
from __future__ import annotations

import ast
import json
import subprocess
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch

from src.cranovision.data.preprocessing_v2 import MODALITY_ORDER_V2
from src.cranovision.inference.sliding_window_v2 import SlidingWindowConfigV2
from src.cranovision.training.capacity_check_v2 import (
    PRIOR_COLAB_SMOKE_SUMMARY_REF,
    USER_REPORTED_KAGGLE_SOURCE_URL,
    CapacityCheckConfigV2,
    evaluate_capacity_check_acceptance_v2,
    inspect_prior_colab_smoke_summary_v2,
    is_oom_error_v2,
    release_gpu_memory_v2,
    run_optional_bs2_capacity_probe_v2,
    run_sliding_window_capacity_probe_v2,
    run_training_step_capacity_probe_v2,
)
from src.cranovision.training.losses_v2 import DiceCELossConfigV2, SoftmaxDiceCELossV2
from src.cranovision.training.runtime_checks_v2 import (
    StaleKernelError,
    bootstrap_repo_checkout_v2,
)
from src.cranovision.training.smoke_test_v2 import (
    ATTENTION_UNET_PRESETS_V2,
    DATASET_DOWNLOAD_PROVENANCE,
    AttentionUNetV2Config,
    build_attention_unet_v2,
    count_model_parameters_v2,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _tiny_cfg() -> AttentionUNetV2Config:
    return AttentionUNetV2Config(
        preset_name="unit_proxy",
        is_baseline_architecture=False,
        in_channels=4,
        out_channels=5,
        channels=(8, 16, 32),
        strides=(2, 2),
        dropout=0.0,
    )


def _synthetic_batch(batch_size: int = 2, shape=(32, 32, 32), seed: int = 12):
    rng = np.random.default_rng(seed)
    imgs = rng.normal(0.0, 0.5, size=(batch_size, 4, *shape)).astype(np.float32)
    lbls = np.zeros((batch_size, 1, *shape), dtype=np.int64)
    lbls[:, 0, 4:12, 4:12, 4:12] = 1
    lbls[:, 0, 12:20, 4:12, 4:12] = 2
    lbls[:, 0, 4:12, 12:20, 12:20] = 3
    lbls[:, 0, 12:20, 12:20, 12:20] = 4
    return torch.from_numpy(imgs), torch.from_numpy(lbls)


def test_capacity_check_v2_isolated_from_legacy() -> None:
    """capacity_check_v2.py must not import any legacy four-class training/model/inference module."""
    p = REPO_ROOT / "src" / "cranovision" / "training" / "capacity_check_v2.py"
    forbidden = (
        "models.attention_unet",
        "training.trainer",
        "training.losses",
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


def test_capacity_config_defaults_and_baseline_full_contract() -> None:
    """Default capacity config targets baseline_full (4-in/5-out, 23.629M, 128^3, AMP, sw=1, bs2 opt-in)."""
    cfg = CapacityCheckConfigV2()
    assert cfg.preset_name == "baseline_full"
    assert cfg.patch_size == (128, 128, 128)
    assert cfg.sw_roi_size == (128, 128, 128)
    assert cfg.sw_batch_size == 1
    assert cfg.use_amp is True
    assert cfg.run_batch_size_2 is False

    base_cfg = ATTENTION_UNET_PRESETS_V2[cfg.preset_name]
    assert base_cfg.is_baseline_architecture is True
    assert base_cfg.in_channels == 4 and base_cfg.out_channels == 5
    params = count_model_parameters_v2(build_attention_unet_v2(base_cfg, seed=7))
    assert params["trainable"] == 23_628_677


def test_prior_colab_smoke_evidence_immutable_and_provenance_preserved(tmp_path: Path) -> None:
    """Immutable Colab smoke summary SHA-256 and PENDING_USER_KAGGLE_LINK marker stay intact."""
    assert DATASET_DOWNLOAD_PROVENANCE == "PENDING_USER_KAGGLE_LINK"
    assert "kaggle.com/datasets/nguyenthanhkhanh/brats2024-small-dataset" in USER_REPORTED_KAGGLE_SOURCE_URL

    # Missing file path (simulates fresh cloud checkout without local outputs/)
    missing = inspect_prior_colab_smoke_summary_v2(tmp_path / "absent.json")
    assert missing["available_on_runtime"] is False
    assert missing["immutable_reference"]["expected_sha256"] == PRIOR_COLAB_SMOKE_SUMMARY_REF["expected_sha256"]

    # Real local immutable copy when present
    local_ev = REPO_ROOT / PRIOR_COLAB_SMOKE_SUMMARY_REF["relative_path"]
    if local_ev.is_file():
        info = inspect_prior_colab_smoke_summary_v2(local_ev)
        assert info["available_on_runtime"] is True
        assert info["sha256_matches_immutable_evidence"] is True
        assert info["historical_pending_marker_preserved"] is True
        assert info["prior_preset"] == "smoke_reduced"
        assert info["prior_overall_status"] == "PASS"


def test_training_step_and_sliding_window_capacity_probes_and_gated_bs2(tmp_path: Path) -> None:
    """End-to-end CPU proxy verifies bs=1, image-only sw=1, gated bs=2, and memory cleanup fields."""
    cfg = _tiny_cfg()
    loss_fn = SoftmaxDiceCELossV2(DiceCELossConfigV2())
    x, y = _synthetic_batch(batch_size=2, shape=(32, 32, 32), seed=19)

    bs1 = run_training_step_capacity_probe_v2(
        model_config=cfg,
        loss_fn=loss_fn,
        batch_image=x,
        batch_label=y,
        batch_size=1,
        device=torch.device("cpu"),
        use_amp=True,  # safely falls back to fp32 on CPU while recording use_amp_effective=False
        seed=19,
        phase_name="train_step_bs1",
    )
    assert bs1["status"] == "PASSED"
    assert bs1["passed"] is True
    assert bs1["oom"] is False
    assert bs1["batch_size"] == 1
    assert bs1["input_shape"] == [1, 4, 32, 32, 32]
    assert bs1["logits_shape"] == [1, 5, 32, 32, 32]
    assert bs1["use_amp_effective"] is False
    assert bs1["n_params_with_grad"] > 0 and bs1["total_grad_norm"] > 0.0
    assert bs1["n_params_updated"] > 0 and bs1["param_update_l2_norm"] > 0.0
    assert bs1["synchronized_step_seconds"] >= 0.0
    assert "post_cleanup_allocated_mb" in bs1 and "post_cleanup_reserved_mb" in bs1

    # Synthetic image-only NIfTI case for Phase 2 sliding-window probe
    shape = (40, 44, 36)
    affine = np.diag([-1.0, 1.0, 1.0, 1.0])
    case_dir = tmp_path / "BraTS-GLI-88888-100"
    case_dir.mkdir(parents=True)
    rng = np.random.default_rng(19)
    image_only = {}
    for mod in MODALITY_ORDER_V2:
        vol = np.zeros(shape, dtype=np.float32)
        vol[6:34, 6:38, 6:30] = rng.uniform(20.0, 100.0, size=(28, 32, 24)).astype(np.float32)
        p = case_dir / f"BraTS-GLI-88888-100-{mod}.nii.gz"
        nib.save(nib.Nifti1Image(vol, affine), str(p))
        image_only[mod] = p

    # Passing 'seg' must be rejected explicitly
    with pytest.raises(ValueError, match="must NOT contain 'seg'"):
        run_sliding_window_capacity_probe_v2(
            model_config=cfg,
            image_only_paths={**image_only, "seg": tmp_path / "fake_seg.nii.gz"},
            case_id="BraTS-GLI-88888-100",
            sw_config=SlidingWindowConfigV2(roi_size=(32, 32, 32), sw_batch_size=1),
            device=torch.device("cpu"),
        )

    sw = run_sliding_window_capacity_probe_v2(
        model_config=cfg,
        image_only_paths=image_only,
        case_id="BraTS-GLI-88888-100",
        sw_config=SlidingWindowConfigV2(roi_size=(32, 32, 32), overlap=0.5, sw_batch_size=1),
        device=torch.device("cpu"),
        save_native_nifti_path=tmp_path / "cap_pred.nii.gz",
    )
    assert sw["status"] == "PASSED"
    assert sw["passed"] is True
    assert sw["image_only_inference"] is True
    assert sw["sliding_window_stats"]["eval_mode_enforced"] is True
    assert sw["sliding_window_stats"]["min_voxel_coverage"] >= 1
    assert sw["native_geometry_verified"]["matches_input_shape"] is True
    assert sw["native_geometry_verified"]["matches_input_axcodes"] is True

    # Phase 3 disabled by default -> SKIPPED
    bs2_skip = run_optional_bs2_capacity_probe_v2(
        enable_batch_size_2=False,
        bs1_result=bs1,
        model_config=cfg,
        loss_fn=loss_fn,
        batch_image=x,
        batch_label=y,
        device=torch.device("cpu"),
    )
    assert bs2_skip["status"] == "SKIPPED"
    acc_skip = evaluate_capacity_check_acceptance_v2(
        data_validation_passed=True, bs1_result=bs1, sw_result=sw, bs2_result=bs2_skip
    )
    assert acc_skip["overall_status"] == "PASS"
    assert acc_skip["core_bs1_sw1_passed"] is True
    assert acc_skip["all_enabled_passed"] is True
    assert acc_skip["micro_overfit_required"] is False
    assert acc_skip["skipped_checks"] == ["train_step_bs2"]

    # Phase 3 explicitly enabled after bs=1 passes -> PASSED
    bs2_run = run_optional_bs2_capacity_probe_v2(
        enable_batch_size_2=True,
        bs1_result=bs1,
        model_config=cfg,
        loss_fn=loss_fn,
        batch_image=x,
        batch_label=y,
        device=torch.device("cpu"),
    )
    assert bs2_run["status"] == "PASSED" and bs2_run["batch_size"] == 2
    acc_all = evaluate_capacity_check_acceptance_v2(
        data_validation_passed=True, bs1_result=bs1, sw_result=sw, bs2_result=bs2_run
    )
    assert acc_all["overall_status"] == "PASS"
    assert acc_all["skipped_checks"] == []
    assert "train_step_bs2" in acc_all["passed_checks"]


def test_honest_oom_recording_without_silent_fallback_and_bs2_gating(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulated OOM records OOM_FAILED honestly without mutating preset/patch size and blocks bs=2 if bs=1 OOMs."""
    assert is_oom_error_v2(torch.cuda.OutOfMemoryError("CUDA out of memory")) is True
    assert is_oom_error_v2(RuntimeError("CUBLAS_STATUS_ALLOC_FAILED")) is True
    assert is_oom_error_v2(ValueError("normal error")) is False

    base_cfg = ATTENTION_UNET_PRESETS_V2["baseline_full"]
    loss_fn = SoftmaxDiceCELossV2(DiceCELossConfigV2())
    x, y = _synthetic_batch(batch_size=2, shape=(32, 32, 32), seed=33)

    class _OOMModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(1))

        def forward(self, inp):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")

    monkeypatch.setattr(
        "src.cranovision.training.capacity_check_v2.build_attention_unet_v2",
        lambda cfg, seed=None: _OOMModel(),
    )

    oom_bs1 = run_training_step_capacity_probe_v2(
        model_config=base_cfg,
        loss_fn=loss_fn,
        batch_image=x,
        batch_label=y,
        batch_size=1,
        device=torch.device("cpu"),
        phase_name="train_step_bs1",
    )
    assert oom_bs1["status"] == "OOM_FAILED"
    assert oom_bs1["oom"] is True
    assert oom_bs1["passed"] is False
    # Architecture and patch size were NOT silently changed!
    assert oom_bs1["preset_name"] == "baseline_full"
    assert oom_bs1["channels"] == [32, 64, 128, 256, 512]
    assert oom_bs1["patch_size"] == [32, 32, 32]
    assert "out of memory" in oom_bs1["error_message"].lower()

    # When bs=1 OOMs, bs=2 MUST NOT be attempted even when enable_batch_size_2=True
    bs2_blocked = run_optional_bs2_capacity_probe_v2(
        enable_batch_size_2=True,
        bs1_result=oom_bs1,
        model_config=base_cfg,
        loss_fn=loss_fn,
        batch_image=x,
        batch_label=y,
        device=torch.device("cpu"),
    )
    assert bs2_blocked["status"] == "SKIPPED_BS1_FAILED"
    assert bs2_blocked["skipped"] is True

    acc_oom = evaluate_capacity_check_acceptance_v2(
        data_validation_passed=True,
        bs1_result=oom_bs1,
        sw_result={"status": "PASSED", "oom": False},
        bs2_result=bs2_blocked,
    )
    assert acc_oom["overall_status"] == "OOM_FAILED"
    assert acc_oom["core_bs1_sw1_passed"] is False
    assert acc_oom["all_enabled_passed"] is False
    assert acc_oom["oom_checks"] == ["train_step_bs1"]
    assert acc_oom["skipped_checks"] == ["train_step_bs2"]

    # When bs=1 and sw=1 pass, but opt-in bs=2 OOMs -> PARTIAL_BS1_AND_SW1_PASS_BS2_OOM
    oom_bs2 = run_optional_bs2_capacity_probe_v2(
        enable_batch_size_2=True,
        bs1_result={"passed": True, "status": "PASSED"},
        model_config=base_cfg,
        loss_fn=loss_fn,
        batch_image=x,
        batch_label=y,
        device=torch.device("cpu"),
    )
    assert oom_bs2["status"] == "OOM_FAILED" and oom_bs2["oom"] is True
    acc_partial = evaluate_capacity_check_acceptance_v2(
        data_validation_passed=True,
        bs1_result={"status": "PASSED", "oom": False},
        sw_result={"status": "PASSED", "oom": False},
        bs2_result=oom_bs2,
    )
    assert acc_partial["overall_status"] == "PARTIAL_BS1_AND_SW1_PASS_BS2_OOM"
    assert acc_partial["core_bs1_sw1_passed"] is True
    assert acc_partial["all_enabled_passed"] is False
    assert acc_partial["oom_checks"] == ["train_step_bs2"]

    # Cleanup helper returns cleanly on CPU/GPU
    mem = release_gpu_memory_v2(torch.device("cpu"))
    assert mem == {"allocated_mb": None, "reserved_mb": None}


def _make_bare_remote_with_two_commits(tmp_path: Path):
    """
    Create a local bare Git remote with:
      - commit_old on 'develop': has src/cranovision/__init__.py ONLY (missing capacity_check_v2.py)
      - commit_new on 'develop': adds src/cranovision/training/capacity_check_v2.py
    """
    bare = tmp_path / "origin_remote.git"
    work = tmp_path / "seed_work"
    subprocess.run(["git", "init", "--bare", str(bare)], check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["git", "init", "-b", "develop", str(work)], check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(work), check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=str(work), check=True)
    subprocess.run(["git", "remote", "add", "origin", str(bare)], cwd=str(work), check=True)

    (work / "src" / "cranovision").mkdir(parents=True)
    (work / "src" / "cranovision" / "__init__.py").write_text("# old commit\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(work), check=True)
    subprocess.run(["git", "commit", "-m", "old commit without capacity module"], cwd=str(work), check=True, stdout=subprocess.DEVNULL)
    commit_old = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(work), text=True).strip()

    (work / "src" / "cranovision" / "training").mkdir(parents=True)
    (work / "src" / "cranovision" / "training" / "capacity_check_v2.py").write_text("# new capacity module\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(work), check=True)
    subprocess.run(["git", "commit", "-m", "add capacity_check_v2"], cwd=str(work), check=True, stdout=subprocess.DEVNULL)
    commit_new = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(work), text=True).strip()

    subprocess.run(["git", "push", "-u", "origin", "develop"], cwd=str(work), check=True, stderr=subprocess.DEVNULL)
    return bare, commit_old, commit_new


def _load_notebook_bootstrap_fn():
    """Extract the standalone bootstrap_repo_cell function directly from the Milestone 2C.3 notebook Cell 1."""
    nb_path = REPO_ROOT / "research" / "training" / "milestone2c3_capacity_check_colab_kaggle.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cell_src = "".join(nb["cells"][2]["source"])
    # Execute ONLY the definitions before REPO_ROOT = find_repo_root()
    defs_only = cell_src.split("REPO_ROOT = find_repo_root()")[0]
    ns = {}
    exec(compile(defs_only, str(nb_path), "exec"), ns)
    return ns["bootstrap_repo_cell"]


@pytest.mark.parametrize("use_notebook_cell", [False, True])
def test_bootstrap_fresh_older_clean_dirty_conflict_and_restart_guard(
    tmp_path: Path, use_notebook_cell: bool
) -> None:
    """
    Verify BOTH runtime_checks_v2.bootstrap_repo_checkout_v2 AND the live Cell 1
    code extracted from milestone2c3_capacity_check_colab_kaggle.ipynb across:
      1. Fresh destination (absent or empty directory) -> clones & checks out pin.
      2. Older clean checkout missing capacity_check_v2.py -> fetches, checks out
         pin, confirms HEAD & required module (never re-clones into non-empty dir).
      3. Dirty checkout -> refuses clearly and preserves local modifications/files.
      4. Conflicting non-Git directory -> rejects clearly without deleting files.
      5. Wrong origin remote -> rejects clearly without modifying repo.
      6. Already-imported CranioVision modules + HEAD change -> requires kernel restart.
    """
    bare, commit_old, commit_new = _make_bare_remote_with_two_commits(tmp_path)
    fn = _load_notebook_bootstrap_fn() if use_notebook_cell else bootstrap_repo_checkout_v2

    # 1. Fresh absent destination -> clones & checks out pinned new commit
    fresh_dest = tmp_path / "fresh_clone"
    res_fresh = fn(
        fresh_dest,
        repo_url=str(bare),
        git_branch="develop",
        pinned_commit_sha=commit_new,
        is_cloud=True,
        loaded_modules={},
    )
    assert res_fresh["action"] == "cloned_fresh"
    assert res_fresh["head_after"] == commit_new
    assert res_fresh["required_module_exists"] is True
    assert (fresh_dest / "src" / "cranovision" / "training" / "capacity_check_v2.py").is_file()

    # 1b. Fresh EMPTY existing directory -> also clones cleanly
    empty_dest = tmp_path / "empty_existing_dir"
    empty_dest.mkdir()
    res_empty = fn(
        empty_dest,
        repo_url=str(bare),
        git_branch="develop",
        pinned_commit_sha=commit_new,
        is_cloud=True,
        loaded_modules={},
    )
    assert res_empty["action"] == "cloned_fresh"
    assert res_empty["head_after"] == commit_new

    # 2. Existing older clean checkout missing capacity_check_v2.py -> fetches & checks out pin
    older_dest = tmp_path / "older_clean_checkout"
    subprocess.run(["git", "clone", "--branch", "develop", str(bare), str(older_dest)], check=True, stderr=subprocess.DEVNULL)
    subprocess.run(["git", "checkout", commit_old], cwd=str(older_dest), check=True, stderr=subprocess.DEVNULL)
    assert not (older_dest / "src" / "cranovision" / "training" / "capacity_check_v2.py").exists()

    res_older = fn(
        older_dest,
        repo_url=str(bare),
        git_branch="develop",
        pinned_commit_sha=commit_new,
        is_cloud=True,
        loaded_modules={},
    )
    assert res_older["action"] == "fetched_and_checked_out_pin"
    assert res_older["head_before"] == commit_old
    assert res_older["head_after"] == commit_new
    assert res_older["head_changed"] is True
    assert (older_dest / "src" / "cranovision" / "training" / "capacity_check_v2.py").is_file()

    # 3. Dirty checkout -> refuses clearly and preserves local edits & untracked files
    dirty_dest = tmp_path / "dirty_checkout"
    subprocess.run(["git", "clone", "--branch", "develop", str(bare), str(dirty_dest)], check=True, stderr=subprocess.DEVNULL)
    subprocess.run(["git", "checkout", commit_old], cwd=str(dirty_dest), check=True, stderr=subprocess.DEVNULL)
    sentinel = dirty_dest / "my_local_notes.txt"
    sentinel.write_text("do not delete me\n", encoding="utf-8")
    init_file = dirty_dest / "src" / "cranovision" / "__init__.py"
    init_file.write_text("# local edit\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="uncommitted or untracked changes"):
        fn(
            dirty_dest,
            repo_url=str(bare),
            git_branch="develop",
            pinned_commit_sha=commit_new,
            is_cloud=True,
            loaded_modules={},
        )
    # Local changes must be 100% preserved
    assert sentinel.read_text(encoding="utf-8") == "do not delete me\n"
    assert init_file.read_text(encoding="utf-8") == "# local edit\n"
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(dirty_dest), text=True).strip() == commit_old

    # 4. Conflicting non-Git directory -> rejects clearly without deleting files
    conflict_dir = tmp_path / "non_git_conflict"
    conflict_dir.mkdir()
    keep_file = conflict_dir / "existing_user_file.txt"
    keep_file.write_text("keep intact\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="Conflicting non-Git path"):
        fn(
            conflict_dir,
            repo_url=str(bare),
            git_branch="develop",
            pinned_commit_sha=commit_new,
            is_cloud=True,
            loaded_modules={},
        )
    assert keep_file.read_text(encoding="utf-8") == "keep intact\n"

    # 5. Wrong origin remote -> rejects clearly
    wrong_remote_dest = tmp_path / "wrong_remote"
    subprocess.run(["git", "clone", "--branch", "develop", str(bare), str(wrong_remote_dest)], check=True, stderr=subprocess.DEVNULL)
    subprocess.run(["git", "remote", "set-url", "origin", "https://github.com/other/OtherRepo.git"], cwd=str(wrong_remote_dest), check=True)
    with pytest.raises(RuntimeError, match="origin remote"):
        fn(
            wrong_remote_dest,
            repo_url=str(bare),
            git_branch="develop",
            pinned_commit_sha=commit_new,
            is_cloud=True,
            loaded_modules={},
        )

    # 6. Already-imported CranioVision modules when checkout changes HEAD -> requires kernel restart!
    restart_dest = tmp_path / "restart_guard_checkout"
    subprocess.run(["git", "clone", "--branch", "develop", str(bare), str(restart_dest)], check=True, stderr=subprocess.DEVNULL)
    subprocess.run(["git", "checkout", commit_old], cwd=str(restart_dest), check=True, stderr=subprocess.DEVNULL)

    expected_exc = RuntimeError if use_notebook_cell else StaleKernelError
    with pytest.raises(expected_exc, match="Restart"):
        fn(
            restart_dest,
            repo_url=str(bare),
            git_branch="develop",
            pinned_commit_sha=commit_new,
            is_cloud=True,
            loaded_modules={"src.cranovision.training.smoke_test_v2": object()},
        )

