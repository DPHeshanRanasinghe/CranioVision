"""Focused regression tests for controlled SwinUNETR Fold 0 CT-SSL encoder init (v2)."""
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
import torch.nn.functional as F

from src.cranovision.analysis.dataset_audit import compute_file_sha256
from src.cranovision.data.loaders_v2 import AugmentationConfigV2, PatchSamplingConfigV2
from src.cranovision.data.preprocessing_v2 import MODALITY_ORDER_V2, PreprocessConfigV2
from src.cranovision.training import swin_unetr_ct_ssl_init_v2 as ct_mod
from src.cranovision.training.swin_unetr_ct_ssl_init_v2 import (
    CT_SSL_CHANNEL_ADAPTATION_POLICY,
    CT_SSL_DEFAULT_OUTPUT_SUBDIR,
    CT_SSL_DEFAULT_RUN_ID,
    CT_SSL_EXCLUDED_SOURCE_KEYS,
    CT_SSL_EXPECTED_BYTES,
    CT_SSL_EXPECTED_ENCODER_STATE_TENSORS,
    CT_SSL_EXPECTED_EXACT_MATCH_COUNT,
    CT_SSL_EXPECTED_NON_ENCODER_STATE_TENSORS,
    CT_SSL_EXPECTED_REMAINING_RANDOM_PARAMS,
    CT_SSL_EXPECTED_SHA256,
    CT_SSL_EXPECTED_SOURCE_TENSOR_COUNT,
    CT_SSL_EXPECTED_TRANSFERRED_PARAMS,
    CT_SSL_INIT_MODE,
    CT_SSL_PATCH_EMBED_BIAS_KEY,
    CT_SSL_PATCH_EMBED_WEIGHT_KEY,
    CT_SSL_PROVENANCE_AND_LICENSE_EVIDENCE_V2,
    apply_audited_ct_ssl_encoder_init_v2,
    build_ct_ssl_experiment_protocol_spec_v2,
    build_ct_ssl_initialization_contract_v2,
    build_ct_ssl_swin_unetr_config_v2,
    default_ct_ssl_forbidden_roots_v2,
    run_swin_unetr_ct_ssl_preflight_v2,
    run_swin_unetr_fold0_ct_ssl_v2,
    verify_ct_ssl_non_encoder_parity_vs_scratch_v2,
    verify_ct_ssl_sampling_plan_parity_v2,
)
from src.cranovision.training.swin_unetr_fold0_v2 import (
    SWIN_UNETR_DEFAULT_SEED,
    SWIN_UNETR_EXPECTED_PARAMS_F48,
    SWIN_UNETR_PRESETS_V2,
    SwinUNETRFold0ConfigV2,
    build_swin_unetr_v2,
    validate_swin_unetr_resume_compatibility_v2,
    verify_swin_unetr_output_isolation_v2,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
AUDITED_CKPT_PATH = REPO_ROOT / "outputs" / "swin_unetr_pretrained_audit" / "model_swinvit.pt"
SCRATCH_HIST_PATH = (
    REPO_ROOT
    / "outputs"
    / "swin_unetr_latest_review"
    / "outputs"
    / "swin_unetr_fold0_baseline"
    / "epoch_history.json"
)
KAGGLE_NB_PATH = REPO_ROOT / "research" / "training" / "swin_unetr_fold0_ct_ssl_init_kaggle.ipynb"
PROTOCOL_DOC_PATH = REPO_ROOT / "research" / "training" / "SWIN_UNETR_FOLD0_CT_SSL_INIT_PROTOCOL.md"


def _write_synthetic_brats_case(
    root: Path,
    case_id: str,
    *,
    patient_id: str,
    partition: str,
    shape: tuple[int, int, int] = (64, 64, 64),
    seed: int = 0,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    cdir = root / case_id
    cdir.mkdir(parents=True, exist_ok=True)
    affine = np.eye(4, dtype=np.float32)
    grid = np.indices(shape)
    c = np.array(shape) / 2.0
    dist2 = sum((grid[i] - c[i]) ** 2 for i in range(3))
    brain = dist2 <= (min(shape) * 0.42) ** 2

    img_paths: List[str] = []
    for m_idx, mod in enumerate(MODALITY_ORDER_V2):
        vol = np.zeros(shape, dtype=np.float32)
        vol[brain] = np.clip(rng.normal(500.0 + 40.0 * m_idx, 50.0, int(brain.sum())), 10.0, None).astype(np.float32)
        p = cdir / f"{case_id}-{mod}.nii.gz"
        nib.save(nib.Nifti1Image(vol, affine), str(p))
        img_paths.append(str(p))

    seg = np.zeros(shape, dtype=np.uint8)
    seg[dist2 <= (min(shape) * 0.25) ** 2] = 2
    seg[24:32, 24:32, 24:32] = 4
    seg[32:40, 32:40, 32:40] = 3
    seg[36:40, 36:40, 36:40] = 1
    seg_path = cdir / f"{case_id}-seg.nii.gz"
    nib.save(nib.Nifti1Image(seg, affine), str(seg_path))
    return {
        "case_id": case_id,
        "patient_id": patient_id,
        "partition": partition,
        "image": img_paths,
        "label": str(seg_path),
    }


def _make_synthetic_1ch_ssl_checkpoint(
    dest: Path,
    *,
    preset: str = "swin_unetr_f24",
    seed: int = 9999,
) -> tuple[Path, str]:
    """Create a valid synthetic legacy 1-channel SSL checkpoint matching model_swinvit.pt schema."""
    ref_model, _ = build_swin_unetr_v2(SWIN_UNETR_PRESETS_V2[preset], seed=seed, strict_monai_pin=False)
    state_dict: Dict[str, torch.Tensor] = {}
    for k, v in ref_model.state_dict().items():
        if not k.startswith("swinViT."):
            continue
        legacy_k = "module." + k.removeprefix("swinViT.")
        legacy_k = legacy_k.replace(".mlp.linear1.", ".mlp.fc1.").replace(".mlp.linear2.", ".mlp.fc2.")
        if k == CT_SSL_PATCH_EMBED_WEIGHT_KEY:
            # 1-channel source kernel (F, 1, 2, 2, 2)
            state_dict[legacy_k] = v[:, :1, :, :, :].detach().cpu().clone() * 2.0 + 0.1
        else:
            state_dict[legacy_k] = v.detach().cpu().clone() + (0.05 if v.is_floating_point() else 0)

    # Add the exact 8 audited source-only tensors
    for excl_k in sorted(CT_SSL_EXCLUDED_SOURCE_KEYS):
        state_dict[excl_k] = torch.zeros(4, dtype=torch.float32)

    payload = {
        "epoch": 999,  # Must be explicitly ignored!
        "state_dict": state_dict,
        "optimizer": {"state": {}, "param_groups": [{"lr": 9.99}]},  # Must be explicitly ignored!
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(dest))
    return dest, compute_file_sha256(dest)


def _make_tiny_ct_ssl_config(*, run_training: bool, max_epochs: int = 2) -> SwinUNETRFold0ConfigV2:
    tiny_patch = (64, 64, 64)
    return build_ct_ssl_swin_unetr_config_v2(
        run_id="swin_unetr_ct_ssl_unit_test_tiny",
        run_training=run_training,
        model_preset="swin_unetr_f24",
        max_epochs=max_epochs,
        samples_per_epoch=2,
        val_every_n_epochs=1,
        use_amp=False,
        num_workers=0,
        pin_memory=False,
        cache_mode="memory",
        val_n_bootstrap=20,
        patch_size=tiny_patch,
        sw_roi_size=tiny_patch,
        preprocess_config=PreprocessConfigV2(min_spatial_size=tiny_patch),
        sampling_config=PatchSamplingConfigV2(patch_size=tiny_patch, foreground_prob=0.67),
        aug_config=AugmentationConfigV2(enabled=False),
    )


def test_config_output_isolation_and_provenance_disclosures(tmp_path: Path) -> None:
    cfg = build_ct_ssl_swin_unetr_config_v2()
    base_cfg = SwinUNETRFold0ConfigV2()
    assert cfg.run_id == CT_SSL_DEFAULT_RUN_ID
    assert cfg.run_id != base_cfg.run_id
    assert cfg.run_training is False
    assert cfg.fold == 0
    assert cfg.outer_test_locked is True
    assert cfg.seed == SWIN_UNETR_DEFAULT_SEED
    assert cfg.max_epochs == base_cfg.max_epochs == 50
    assert cfg.val_every_n_epochs == base_cfg.val_every_n_epochs == 2
    assert cfg.lr == base_cfg.lr == 1e-4
    assert cfg.weight_decay == base_cfg.weight_decay == 1e-4
    assert cfg.early_stopping_patience == base_cfg.early_stopping_patience == 5
    assert cfg.early_stopping_min_delta == base_cfg.early_stopping_min_delta == 0.002
    assert cfg.loss_config.to_dict() == base_cfg.loss_config.to_dict()
    assert cfg.preprocess_config.to_dict() == base_cfg.preprocess_config.to_dict()
    assert cfg.sampling_config.to_dict() == base_cfg.sampling_config.to_dict()
    assert cfg.aug_config.to_dict() == base_cfg.aug_config.to_dict()

    forbidden = default_ct_ssl_forbidden_roots_v2(tmp_path)
    iso = verify_swin_unetr_output_isolation_v2(
        output_dir=tmp_path / CT_SSL_DEFAULT_OUTPUT_SUBDIR,
        forbidden_roots=forbidden,
    )
    assert iso["isolated"] is True

    with pytest.raises(ValueError, match="overlaps forbidden"):
        verify_swin_unetr_output_isolation_v2(
            output_dir=tmp_path / "swin_unetr_fold0_baseline",
            forbidden_roots=forbidden,
        )

    prov = CT_SSL_PROVENANCE_AND_LICENSE_EVIDENCE_V2
    assert prov["pretraining_cohort_and_overlap_limits"]["certified_leakage_free"] is False
    assert prov["pretraining_cohort_and_overlap_limits"]["patient_overlap_verified"] is False
    assert prov["parameter_coverage_disclosure"]["fully_pretrained"] is False
    assert prov["parameter_coverage_disclosure"]["transferred_encoder_parameters"] == CT_SSL_EXPECTED_TRANSFERRED_PARAMS
    assert prov["parameter_coverage_disclosure"]["total_parameters"] == SWIN_UNETR_EXPECTED_PARAMS_F48

    spec = build_ct_ssl_experiment_protocol_spec_v2(cfg)
    assert spec["config"]["initialization"]["mode"] == CT_SSL_INIT_MODE
    assert spec["config"]["initialization"]["encoder_frozen"] is False
    assert spec["config"]["initialization"]["inference_tta_enabled"] is False


@pytest.mark.skipif(
    not AUDITED_CKPT_PATH.is_file(),
    reason="Private audited model_swinvit.pt not present in this checkout",
)
def test_real_audited_checkpoint_transfer_and_non_encoder_parity() -> None:
    arch = SWIN_UNETR_PRESETS_V2["swin_unetr_f48"]
    model, _ = build_swin_unetr_v2(arch, seed=SWIN_UNETR_DEFAULT_SEED, strict_monai_pin=True)

    # Wrong SHA-256 or byte count must be rejected before loading
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        apply_audited_ct_ssl_encoder_init_v2(model, AUDITED_CKPT_PATH, expected_sha256="0" * 64)
    with pytest.raises(ValueError, match="byte-length mismatch"):
        apply_audited_ct_ssl_encoder_init_v2(model, AUDITED_CKPT_PATH, expected_bytes=12345)

    rng_before = torch.get_rng_state().clone()
    report = apply_audited_ct_ssl_encoder_init_v2(
        model,
        AUDITED_CKPT_PATH,
        expected_sha256=CT_SSL_EXPECTED_SHA256,
        expected_bytes=CT_SSL_EXPECTED_BYTES,
        strict_official_counts=True,
    )
    rng_after = torch.get_rng_state()
    assert torch.equal(rng_before, rng_after), "Transfer must consume zero PyTorch RNG calls."

    assert report["source_checkpoint"]["sha256"] == CT_SSL_EXPECTED_SHA256
    assert report["source_checkpoint"]["bytes"] == CT_SSL_EXPECTED_BYTES
    assert report["source_state_tensors"] == CT_SSL_EXPECTED_SOURCE_TENSOR_COUNT
    assert report["exact_shape_matches"] == CT_SSL_EXPECTED_EXACT_MATCH_COUNT
    assert report["encoder_state_tensors_loaded"] == CT_SSL_EXPECTED_ENCODER_STATE_TENSORS
    assert report["non_encoder_state_tensors_unchanged"] == CT_SSL_EXPECTED_NON_ENCODER_STATE_TENSORS
    assert report["excluded_source_tensors"] == sorted(CT_SSL_EXCLUDED_SOURCE_KEYS)
    assert report["total_parameters"] == SWIN_UNETR_EXPECTED_PARAMS_F48
    assert report["transferred_encoder_parameters"] == CT_SSL_EXPECTED_TRANSFERRED_PARAMS
    assert report["remaining_fresh_random_parameters"] == CT_SSL_EXPECTED_REMAINING_RANDOM_PARAMS
    assert report["non_encoder_bit_identical"] is True
    assert report["patch_embed_bias_copied_unchanged"] is True
    assert report["upstream_epoch_ignored"] is True
    assert report["upstream_optimizer_ignored"] is True

    # Verify exact 1->4 repeat/4 arithmetic on synthetic identical 4-channel input
    raw = torch.load(str(AUDITED_CKPT_PATH), map_location="cpu", weights_only=True)["state_dict"]
    w1 = raw["module.patch_embed.proj.weight"]
    b1 = raw["module.patch_embed.proj.bias"]
    w4 = model.state_dict()[CT_SSL_PATCH_EMBED_WEIGHT_KEY]
    b4 = model.state_dict()[CT_SSL_PATCH_EMBED_BIAS_KEY]
    assert torch.equal(b4, b1)
    assert torch.equal(w4, w1.repeat(1, 4, 1, 1, 1) / 4.0)
    gen = torch.Generator().manual_seed(42)
    x1 = torch.randn((1, 1, 4, 4, 4), generator=gen)
    y1 = F.conv3d(x1, w1, b1, stride=2)
    y4 = F.conv3d(x1.repeat(1, 4, 1, 1, 1), w4, b4, stride=2)
    assert torch.allclose(y1, y4, atol=1e-5, rtol=1e-5)

    # Verify bit-for-bit parity of all 33 non-encoder tensors vs independent fresh seed-20260501 model
    parity = verify_ct_ssl_non_encoder_parity_vs_scratch_v2(
        model, arch_config=arch, seed=SWIN_UNETR_DEFAULT_SEED, strict_monai_pin=True
    )
    assert parity["verified"] is True
    assert parity["n_non_encoder_tensors_verified_identical"] == CT_SSL_EXPECTED_NON_ENCODER_STATE_TENSORS
    assert parity["n_encoder_tensors_changed_vs_scratch"] > 0


def test_strict_rejection_of_unexpected_keys_mismatches_and_nonfinite(tmp_path: Path) -> None:
    ckpt_path, ckpt_sha = _make_synthetic_1ch_ssl_checkpoint(tmp_path / "valid_syn.pt")
    arch = SWIN_UNETR_PRESETS_V2["swin_unetr_f24"]
    model, _ = build_swin_unetr_v2(arch, seed=SWIN_UNETR_DEFAULT_SEED)

    ok = apply_audited_ct_ssl_encoder_init_v2(
        model, ckpt_path, expected_sha256=ckpt_sha, expected_bytes=None, strict_official_counts=False
    )
    assert ok["strict_complete_state_load_passed"] is True
    assert ok["non_encoder_bit_identical"] is True

    base_payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)

    def _save_and_sha(name: str, sd: Dict[str, torch.Tensor]) -> tuple[Path, str]:
        p = tmp_path / name
        torch.save({"epoch": 1, "state_dict": sd}, str(p))
        return p, compute_file_sha256(p)

    # 1. Unexpected source key
    sd1 = dict(base_payload["state_dict"])
    sd1["module.unexpected_layer.weight"] = torch.zeros(3)
    p1, s1 = _save_and_sha("unexpected.pt", sd1)
    with pytest.raises(ValueError, match="Unexpected or non-encoder"):
        apply_audited_ct_ssl_encoder_init_v2(model, p1, expected_sha256=s1, expected_bytes=None, strict_official_counts=False)

    # 2. Missing one of the 8 documented excluded keys
    sd2 = dict(base_payload["state_dict"])
    sd2.pop("module.rotation_head.weight")
    p2, s2 = _save_and_sha("missing_excl.pt", sd2)
    with pytest.raises(ValueError, match="Excluded source-only"):
        apply_audited_ct_ssl_encoder_init_v2(model, p2, expected_sha256=s2, expected_bytes=None, strict_official_counts=False)

    # 3. Unreviewed shape mismatch on non-patch tensor
    sd3 = dict(base_payload["state_dict"])
    sd3["module.patch_embed.proj.bias"] = torch.zeros(999)
    p3, s3 = _save_and_sha("bad_shape.pt", sd3)
    with pytest.raises(ValueError, match="Unreviewed shape mismatch"):
        apply_audited_ct_ssl_encoder_init_v2(model, p3, expected_sha256=s3, expected_bytes=None, strict_official_counts=False)

    # 4. Non-finite floating tensor
    sd4 = dict(base_payload["state_dict"])
    bad_b = sd4["module.patch_embed.proj.bias"].clone()
    bad_b[0] = float("nan")
    sd4["module.patch_embed.proj.bias"] = bad_b
    p4, s4 = _save_and_sha("nan_tensor.pt", sd4)
    with pytest.raises(ValueError, match="Non-finite"):
        apply_audited_ct_ssl_encoder_init_v2(model, p4, expected_sha256=s4, expected_bytes=None, strict_official_counts=False)

    # 5. Incomplete encoder coverage
    sd5 = dict(base_payload["state_dict"])
    sd5.pop("module.patch_embed.proj.bias")
    p5, s5 = _save_and_sha("incomplete.pt", sd5)
    with pytest.raises(ValueError, match="Incomplete or extra encoder coverage"):
        apply_audited_ct_ssl_encoder_init_v2(model, p5, expected_sha256=s5, expected_bytes=None, strict_official_counts=False)


def test_sampling_plan_parity_across_50_epochs_and_recovered_scratch_history() -> None:
    res = verify_ct_ssl_sampling_plan_parity_v2(
        fold=0,
        seed=SWIN_UNETR_DEFAULT_SEED,
        max_epochs=50,
        scratch_epoch_history_path=SCRATCH_HIST_PATH if SCRATCH_HIST_PATH.is_file() else None,
    )
    assert res["verified"] is True
    assert res["n_train_scans"] == 118
    assert res["n_epochs_verified"] == 50
    if SCRATCH_HIST_PATH.is_file():
        assert res["recovered_scratch_history_epochs_verified"] == 38


def test_end_to_end_tiny_cpu_preflight_training_recovery_and_cross_init_rejection(tmp_path: Path) -> None:
    data_dir = tmp_path / "raw"
    train_cases = [
        _write_synthetic_brats_case(data_dir, "BraTS-SYN-0001-000", patient_id="BraTS-SYN-0001", partition="train", seed=1),
        _write_synthetic_brats_case(data_dir, "BraTS-SYN-0002-000", patient_id="BraTS-SYN-0002", partition="train", seed=2),
    ]
    val_cases = [
        _write_synthetic_brats_case(data_dir, "BraTS-SYN-0003-000", patient_id="BraTS-SYN-0003", partition="val", seed=3),
        _write_synthetic_brats_case(data_dir, "BraTS-SYN-0004-000", patient_id="BraTS-SYN-0004", partition="val", seed=4),
    ]
    ckpt_path, ckpt_sha = _make_synthetic_1ch_ssl_checkpoint(tmp_path / "syn_ssl.pt")
    device = torch.device("cpu")

    # 1. Opt-in gates off by default
    cfg_off = _make_tiny_ct_ssl_config(run_training=False)
    pf_off = run_swin_unetr_ct_ssl_preflight_v2(
        config=cfg_off,
        pretrained_checkpoint_path=ckpt_path,
        device=device,
        run_preflight=False,
        expected_sha256=ckpt_sha,
        expected_bytes=None,
        strict_official_counts=False,
    )
    assert pf_off["preflight_executed"] is False

    tr_off = run_swin_unetr_fold0_ct_ssl_v2(
        config=cfg_off,
        pretrained_checkpoint_path=ckpt_path,
        data_dir=data_dir,
        run_dir=tmp_path / "out_off",
        cache_dir=tmp_path / "cache",
        device=device,
        expected_sha256=ckpt_sha,
        expected_bytes=None,
        strict_official_counts=False,
        train_case_dicts_override=train_cases,
        val_case_dicts_override=val_cases,
        allow_synthetic_override=True,
    )
    assert tr_off["training_executed"] is False
    assert tr_off["config"]["initialization"]["mode"] == CT_SSL_INIT_MODE

    # 2. Opt-in 2-scan preflight
    pf_on = run_swin_unetr_ct_ssl_preflight_v2(
        config=cfg_off,
        pretrained_checkpoint_path=ckpt_path,
        device=device,
        run_preflight=True,
        n_warmup_steps=0,
        n_timed_steps=1,
        data_dir=data_dir,
        cache_dir=tmp_path / "cache",
        n_val_scans_probe=2,
        expected_sha256=ckpt_sha,
        expected_bytes=None,
        strict_official_counts=False,
        train_case_dicts_override=train_cases,
        val_case_dicts_override=val_cases,
        allow_synthetic_override=True,
    )
    assert pf_on["preflight_executed"] is True
    assert pf_on["status"] == "PASS"
    assert pf_on["measured_val_probe"]["n_val_scans_probed"] == 2
    assert pf_on["model_init_hook_report"]["non_encoder_parity_vs_scratch"]["verified"] is True
    assert pf_on["sampling_plan_parity"]["verified"] is True

    # 3. 1-epoch training starts fresh (epoch 0, NOT upstream epoch 999) + crash recovery into session 2
    cfg_on = _make_tiny_ct_ssl_config(run_training=True, max_epochs=2)
    run_dir_s1 = tmp_path / "ct_ssl_s1"
    res1 = run_swin_unetr_fold0_ct_ssl_v2(
        config=cfg_on,
        pretrained_checkpoint_path=ckpt_path,
        data_dir=data_dir,
        run_dir=run_dir_s1,
        cache_dir=tmp_path / "cache",
        device=device,
        max_epochs_this_session=1,
        verbose_epoch_log=False,
        expected_sha256=ckpt_sha,
        expected_bytes=None,
        strict_official_counts=False,
        train_case_dicts_override=train_cases,
        val_case_dicts_override=val_cases,
        allow_synthetic_override=True,
    )
    assert res1["training_executed"] is True
    assert res1["epochs_completed"] == 1
    assert res1["global_step"] == 2  # Fresh optimizer/scheduler from step 0!
    assert (run_dir_s1 / "ct_ssl_experiment_verification.json").is_file()

    # Cross-initialization resume must be strictly rejected
    ckpt_s1 = torch.load(str(run_dir_s1 / "checkpoints" / "last.pt"), map_location="cpu", weights_only=False)
    scratch_same_id_cfg = cfg_on.to_dict()  # mode='fresh_random_weights'
    with pytest.raises(ValueError, match="initialization"):
        validate_swin_unetr_resume_compatibility_v2(ckpt_s1["config"], scratch_same_id_cfg)

    # Simulate abrupt crash (missing run_metadata.json) and recover cleanly into fresh run_dir_s2
    (run_dir_s1 / "run_metadata.json").unlink()
    run_dir_s2 = tmp_path / "ct_ssl_s2"
    res2 = run_swin_unetr_fold0_ct_ssl_v2(
        config=cfg_on,
        pretrained_checkpoint_path=ckpt_path,
        data_dir=data_dir,
        run_dir=run_dir_s2,
        cache_dir=tmp_path / "cache",
        device=device,
        resume_from_run_dir=run_dir_s1,
        verbose_epoch_log=False,
        expected_sha256=ckpt_sha,
        expected_bytes=None,
        strict_official_counts=False,
        train_case_dicts_override=train_cases,
        val_case_dicts_override=val_cases,
        allow_synthetic_override=True,
    )
    assert res2["epochs_completed"] == 2
    assert res2["run_status"] == "completed"
    assert res2["global_step"] == 4


def test_clean_kaggle_notebook_hygiene_and_protocol_doc() -> None:
    assert KAGGLE_NB_PATH.is_file()
    nb = json.loads(KAGGLE_NB_PATH.read_text(encoding="utf-8"))
    seen_ids = set()
    code_sources: List[str] = []

    for cell in nb["cells"]:
        cid = cell.get("id")
        assert cid and cid not in seen_ids
        seen_ids.add(cid)
        if cell["cell_type"] == "code":
            assert cell.get("outputs", []) == [], f"Cell {cid} must have 0 outputs"
            assert cell.get("execution_count") is None, f"Cell {cid} must have execution_count=None"
            src = "".join(cell["source"])
            tree = ast.parse(src)
            code_sources.append(src)
            # Check keyword args of helper calls against real signatures
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    fn = getattr(ct_mod, node.func.id, None)
                    if callable(fn):
                        sig = inspect.signature(fn)
                        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                        if not has_varkw:
                            valid = set(sig.parameters.keys())
                            for kw in node.keywords:
                                if kw.arg is not None:
                                    assert kw.arg in valid, f"Unknown kwarg {kw.arg!r} in call to {node.func.id}"

    combined = "\n".join(code_sources)
    assert "RUN_PREFLIGHT: bool = False" in combined
    assert "RUN_TRAINING: bool = False" in combined
    assert "run_swin_unetr_ct_ssl_preflight_v2" in combined
    assert "run_swin_unetr_fold0_ct_ssl_v2" in combined
    assert "verify_ct_ssl_sampling_plan_parity_v2" in combined
    assert "load_from(" not in combined

    assert PROTOCOL_DOC_PATH.is_file()
    doc = PROTOCOL_DOC_PATH.read_text(encoding="utf-8")
    for required in (
        "CT-to-MRI encoder transfer",
        "Improvement is a hypothesis, not an expected result",
        "8,063,154",
        "62,192,039",
        "54,128,885",
        "1cf19eca3ed0472daf33dedd2f095b118db16edac0fc53d9e878f328ca68c988",
        "fcb9436fd0899fba5c08dc4687536334ba689ba1",
        "Apache-2.0",
        "certified leakage-free",
        "fully pretrained",
        "RUN_PREFLIGHT = False",
        "RUN_TRAINING = False",
        "0.6581058633",
        "outer test",
    ):
        assert required in doc, f"Missing required disclosure in protocol doc: {required!r}"
