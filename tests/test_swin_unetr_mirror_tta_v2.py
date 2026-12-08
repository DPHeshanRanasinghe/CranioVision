"""Focused unit & integration tests for controlled SwinUNETR 8-view mirror TTA (v2)."""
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
import torch.nn as nn

from src.cranovision.analysis.dataset_audit import compute_file_sha256
from src.cranovision.data.preprocessing_v2 import MODALITY_ORDER_V2, PreprocessConfigV2
from src.cranovision.inference.sliding_window_v2 import SlidingWindowConfigV2, sliding_window_infer_v2
from src.cranovision.training import pilot_train_v2, swin_unetr_fold0_v2, swin_unetr_mirror_tta_v2
from src.cranovision.training.checkpoints_v2 import save_checkpoint_v2
from src.cranovision.training.swin_unetr_fold0_v2 import (
    SWIN_UNETR_PRESETS_V2,
    _checkpoint_weights_fingerprint,
    build_swin_unetr_v2,
    evaluate_swin_unetr_native_val_v2,
)
from src.cranovision.training.swin_unetr_mirror_tta_v2 import (
    IDENTITY_ONLY_AXES_3D_V2,
    MIRROR_TTA_AXES_3D_V2,
    SWIN_TTA_BASELINE_MACRO4_ALL_DICE,
    SWIN_TTA_EXPECTED_BEST_CKPT_SHA256,
    SWIN_TTA_EXPECTED_BEST_WEIGHTS_SHA256,
    SwinUNETRMirrorTTAConfigV2,
    compare_native_prediction_against_saved_baseline_v2,
    mirror_tta_sliding_window_infer_v2,
    run_swin_unetr_mirror_tta_eval_v2,
    run_swin_unetr_tta_preflight_2scan_v2,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TTA_NOTEBOOK_PATH = REPO_ROOT / "research" / "training" / "swin_unetr_fold0_mirror_tta_kaggle.ipynb"


class _EquivariantPointwiseModel(nn.Module):
    """Exact spatial-flip-equivariant 4-in / 5-out model for inverse-flip alignment testing."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv3d(4, 5, kernel_size=1, bias=True)
        with torch.no_grad():
            self.conv.weight.copy_(
                torch.tensor(
                    [
                        [1.2, -0.4, 0.3, -0.2],
                        [-0.5, 1.5, 0.2, 0.1],
                        [0.3, 0.2, 1.4, -0.6],
                        [-0.2, -0.3, 0.4, 1.6],
                        [0.4, -0.6, -0.2, 0.8],
                    ],
                    dtype=torch.float32,
                ).view(5, 4, 1, 1, 1)
            )
            self.conv.bias.copy_(torch.tensor([0.1, -0.2, 0.05, -0.1, 0.15], dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class _ViewDependentProbModel(nn.Module):
    """
    Deterministic mock model whose logits depend on patch corner intensities so
    different flipped views yield distinct probabilities, proving argmax happens
    STRICTLY AFTER averaging softmax probabilities (not majority vote of labels
    and not logit averaging).
    """

    def __init__(self) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, d, h, w = x.shape
        out = torch.zeros((b, 5, d, h, w), dtype=torch.float32, device=x.device)
        # Distinguish view orientation using corner marker x[:, 0, 0, 0, 0]
        # Identity view (corner == 1.0): strongly prefers class 1 (p1~0.88, p2~0.09, p3~0.01)
        # Flipped views (corner != 1.0): mildly prefer class 2 (p2~0.42, p1~0.40, p3~0.06)
        # Majority of hard labels (7/8 views) is class 2, while mean probability favors class 1!
        is_id = bool(x[0, 0, 0, 0, 0].item() > 0.5)
        if is_id:
            logits = torch.tensor([-2.0, 2.5, 0.2, -2.0, -2.0], dtype=torch.float32, device=x.device)
        else:
            logits = torch.tensor([-1.5, 0.95, 1.00, -1.5, -1.5], dtype=torch.float32, device=x.device)
        out[:] = logits.view(1, 5, 1, 1, 1) + 0.0 * self.dummy
        return out


def _write_synthetic_nifti_case(
    root: Path,
    case_id: str,
    *,
    patient_id: str,
    shape: tuple[int, int, int] = (64, 64, 64),
    seed: int = 0,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    cdir = root / case_id
    cdir.mkdir(parents=True, exist_ok=True)
    # Non-trivial diagonal affine with LPS-like sign to verify exact native geometry round-trip
    affine = np.diag([-1.0, -1.0, 1.0, 1.0]).astype(np.float32)
    affine[:3, 3] = np.array([10.0, 20.0, -5.0], dtype=np.float32)

    grid = np.indices(shape)
    c = np.array(shape) / 2.0
    dist2 = sum((grid[i] - c[i]) ** 2 for i in range(3))
    brain = dist2 <= (min(shape) * 0.40) ** 2

    img_paths: List[str] = []
    for m_idx, mod in enumerate(MODALITY_ORDER_V2):
        vol = np.zeros(shape, dtype=np.float32)
        vol[brain] = np.clip(
            rng.normal(loc=400.0 + 40.0 * m_idx, scale=50.0, size=int(brain.sum())), 5.0, None
        ).astype(np.float32)
        p = cdir / f"{case_id}-{mod}.nii.gz"
        nib.save(nib.Nifti1Image(vol, affine), str(p))
        img_paths.append(str(p))

    seg = np.zeros(shape, dtype=np.uint8)
    seg[dist2 <= (min(shape) * 0.24) ** 2] = 2
    seg[24:32, 24:32, 24:32] = 4
    seg[32:40, 32:40, 32:40] = 3
    seg[36:40, 36:40, 36:40] = 1
    seg_path = cdir / f"{case_id}-seg.nii.gz"
    nib.save(nib.Nifti1Image(seg, affine), str(seg_path))
    return {
        "case_id": case_id,
        "patient_id": patient_id,
        "partition": "val",
        "image": img_paths,
        "label": str(seg_path),
    }


def test_tta_config_invariants_and_forbidden_guards() -> None:
    cfg = SwinUNETRMirrorTTAConfigV2()
    assert cfg.run_preflight_2scan is False
    assert cfg.run_full_eval is False
    assert cfg.fold == 0
    assert cfg.partition == "val"
    assert cfg.outer_test_locked is True
    assert cfg.sw_blend_mode == "gaussian"
    assert len(cfg.mirror_axes) == 8
    assert () in cfg.mirror_axes
    assert cfg.mirror_axes == MIRROR_TTA_AXES_3D_V2
    assert cfg.thresholds_applied is False
    assert cfg.postprocessing_applied is False
    assert cfg.class_weights_applied is False

    d = cfg.to_dict()
    assert d["fixed_reference_checkpoint"]["expected_file_sha256"] == SWIN_TTA_EXPECTED_BEST_CKPT_SHA256
    assert d["fixed_reference_checkpoint"]["expected_weights_sha256"] == SWIN_TTA_EXPECTED_BEST_WEIGHTS_SHA256
    assert abs(d["fixed_reference_checkpoint"]["baseline_macro4_all_dice"] - SWIN_TTA_BASELINE_MACRO4_ALL_DICE) < 1e-12

    with pytest.raises(ValueError, match="Fold 0"):
        SwinUNETRMirrorTTAConfigV2(fold=1)
    with pytest.raises(ValueError, match="STRICTLY LOCKED"):
        SwinUNETRMirrorTTAConfigV2(partition="test")
    with pytest.raises(ValueError, match="STRICTLY LOCKED"):
        SwinUNETRMirrorTTAConfigV2(outer_test_locked=False)
    with pytest.raises(ValueError, match="Gaussian"):
        SwinUNETRMirrorTTAConfigV2(sw_blend_mode="constant")
    with pytest.raises(ValueError, match="forbids thresholds"):
        SwinUNETRMirrorTTAConfigV2(thresholds_applied=True)
    with pytest.raises(ValueError, match="forbids thresholds"):
        SwinUNETRMirrorTTAConfigV2(postprocessing_applied=True)
    with pytest.raises(ValueError, match="identity"):
        SwinUNETRMirrorTTAConfigV2(mirror_axes=((2,), (3,)))
    with pytest.raises(ValueError, match="Invalid 5D spatial flip"):
        SwinUNETRMirrorTTAConfigV2(mirror_axes=((), (1,)))


def test_inverse_flip_alignment_and_post_averaging_argmax() -> None:
    # 1. Exact inverse-flip spatial alignment across all 8 views on asymmetric 3D input
    rng = np.random.default_rng(12345)
    # Deliberately asymmetric spatial tensor (different D, H, W sizes > roi_size so sliding windows overlap!)
    vol = torch.from_numpy(rng.normal(size=(1, 4, 24, 28, 32)).astype(np.float32))
    eq_model = _EquivariantPointwiseModel()
    sw_cfg = SlidingWindowConfigV2(roi_size=(16, 16, 16), overlap=0.5, blend_mode="gaussian", sw_batch_size=1)

    w_before = _checkpoint_weights_fingerprint(eq_model.state_dict())
    res_id = sliding_window_infer_v2(eq_model, vol, config=sw_cfg, device=torch.device("cpu"))
    res_tta = mirror_tta_sliding_window_infer_v2(
        eq_model,
        vol,
        sw_config=sw_cfg,
        device=torch.device("cpu"),
        mirror_axes=MIRROR_TTA_AXES_3D_V2,
        return_probabilities=True,
    )
    w_after = _checkpoint_weights_fingerprint(eq_model.state_dict())

    assert w_after == w_before, "Model weights must remain strictly unchanged after TTA inference"
    assert res_tta["n_views"] == 8
    assert res_tta["blend_mode"] == "gaussian"
    # Because _EquivariantPointwiseModel is exact pointwise flip-equivariant and Gaussian blend weights are symmetric,
    # every flipped + unflipped view must match identity to float32 tolerance across ALL voxels!
    max_prob_diff = float((res_tta["probabilities"] - res_id["probabilities"]).abs().max().item())
    assert max_prob_diff < 1e-5, f"Inverse flip alignment error detected: max_prob_diff={max_prob_diff}"
    assert np.array_equal(res_tta["pred_labels_pp"], res_id["pred_labels_pp"])

    # 2. Prove argmax is applied STRICTLY AFTER probability averaging (not majority label vote)
    marker_vol = torch.zeros((1, 4, 16, 16, 16), dtype=torch.float32)
    marker_vol[0, 0, 0, 0, 0] = 1.0  # Unique corner marker present ONLY on identity view
    prob_model = _ViewDependentProbModel()
    sw_cfg_16 = SlidingWindowConfigV2(roi_size=(16, 16, 16), overlap=0.5, blend_mode="gaussian", sw_batch_size=1)
    res_avg = mirror_tta_sliding_window_infer_v2(
        prob_model,
        marker_vol,
        sw_config=sw_cfg_16,
        device=torch.device("cpu"),
        mirror_axes=MIRROR_TTA_AXES_3D_V2,
        return_probabilities=True,
    )
    # Verify exact analytical mean probabilities across 1 identity + 7 non-identity views:
    p_id = torch.softmax(torch.tensor([-2.0, 2.5, 0.2, -2.0, -2.0]), dim=0)
    p_other = torch.softmax(torch.tensor([-1.5, 0.95, 1.00, -1.5, -1.5]), dim=0)
    expected_mean_p = (p_id + 7.0 * p_other) / 8.0
    assert int(torch.argmax(p_other).item()) == 2  # 7/8 views individually pick class 2
    assert int(torch.argmax(expected_mean_p).item()) == 1  # averaged probability picks class 1!
    actual_p = res_avg["probabilities"][0, :, 0, 0, 0]
    assert torch.allclose(actual_p, expected_mean_p, atol=1e-5)
    assert int(res_avg["pred_labels_pp"][0, 0, 0, 0]) == 1


def test_identity_only_exact_parity_and_end_to_end_native_tta_pipeline(tmp_path: Path) -> None:
    data_dir = tmp_path / "brats_synth"
    val_dicts = [
        _write_synthetic_nifti_case(data_dir, "BraTS-GLI-92001-100", patient_id="BraTS-GLI-92001", seed=10),
        _write_synthetic_nifti_case(data_dir, "BraTS-GLI-92002-100", patient_id="BraTS-GLI-92002", seed=20),
    ]

    tiny_patch = (64, 64, 64)
    base_dir = tmp_path / "baseline_immutable"
    tta_dir = tmp_path / "tta_isolated_out"
    cache_dir = tmp_path / "cache"
    ckpt_path = base_dir / "checkpoints" / "best.pt"

    # Build a tiny SwinUNETR f24 checkpoint + saved baseline predictions & eval JSON
    model, _ = build_swin_unetr_v2(SWIN_UNETR_PRESETS_V2["swin_unetr_f24"], seed=20260501, strict_monai_pin=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    save_checkpoint_v2(
        ckpt_path,
        model=model,
        optimizer=opt,
        step=236,
        epoch=27,
        seed=20260501,
        manifest_id="synthetic_manifest",
        manifest_structure_sha256="0" * 64,
        config={"run_id": "synthetic_tta_test"},
    )
    expected_w_sha = _checkpoint_weights_fingerprint(model.state_dict())

    val_loader, _ = swin_unetr_fold0_v2.build_eval_loader_v2(
        fold=0,
        partition="val",
        data_dir=data_dir,
        include_label=True,
        num_workers=0,
        preprocess_config=PreprocessConfigV2(min_spatial_size=tiny_patch),
        cache_mode="memory",
        seed=20260501,
        case_dicts_override=val_dicts,
        allow_synthetic_override=True,
    )
    sw_cfg = SlidingWindowConfigV2(roi_size=tiny_patch, overlap=0.5, blend_mode="gaussian", sw_batch_size=1)
    base_eval = evaluate_swin_unetr_native_val_v2(
        model=model,
        val_loader=val_loader,
        sw_config=sw_cfg,
        device=torch.device("cpu"),
        data_dir=data_dir,
        partition="val",
        n_bootstrap=20,
        seed=20261502,
        checkpoint_role="best",
        checkpoint_path=ckpt_path,
        checkpoint_epoch=27,
        weights_sha256=expected_w_sha,
        save_predictions_dir=base_dir / "native_preds_best",
    )
    base_eval_json = base_dir / "native_val_eval_best.json"
    base_eval_json.write_text(json.dumps(base_eval, indent=2) + "\n", encoding="utf-8")

    # Snapshot baseline directory hashes to guarantee strict immutability
    base_hashes_before = {
        str(p.relative_to(base_dir)): compute_file_sha256(p) for p in sorted(base_dir.rglob("*")) if p.is_file()
    }

    # 1. Default opt-in gates MUST refuse execution when False
    cfg_off = SwinUNETRMirrorTTAConfigV2(
        model_preset="swin_unetr_f24",
        sw_roi_size=tiny_patch,
        use_amp=False,
        preprocess_config=PreprocessConfigV2(min_spatial_size=tiny_patch),
        val_n_bootstrap=20,
        cache_mode="memory",
        run_preflight_2scan=False,
        run_full_eval=False,
    )
    pf_off = run_swin_unetr_tta_preflight_2scan_v2(
        config=cfg_off,
        checkpoint_path=ckpt_path,
        data_dir=data_dir,
        cache_dir=cache_dir,
        output_dir=tta_dir,
        device=torch.device("cpu"),
    )
    assert pf_off["preflight_executed"] is False
    ev_off = run_swin_unetr_mirror_tta_eval_v2(
        config=cfg_off,
        checkpoint_path=ckpt_path,
        data_dir=data_dir,
        cache_dir=cache_dir,
        output_dir=tta_dir,
        device=torch.device("cpu"),
    )
    assert ev_off["full_eval_executed"] is False
    assert not (tta_dir / "native_preds_tta8").exists()

    # 2. Run opt-in 2-scan preflight (uses 2 views including identity on CPU to stay fast while testing full flow)
    cfg_on = SwinUNETRMirrorTTAConfigV2(
        model_preset="swin_unetr_f24",
        sw_roi_size=tiny_patch,
        use_amp=False,
        mirror_axes=((), (2,)),
        preprocess_config=PreprocessConfigV2(min_spatial_size=tiny_patch),
        val_n_bootstrap=20,
        cache_mode="memory",
        run_preflight_2scan=True,
        run_full_eval=True,
        preflight_n_scans=2,
    )
    pf_res = run_swin_unetr_tta_preflight_2scan_v2(
        config=cfg_on,
        checkpoint_path=ckpt_path,
        data_dir=data_dir,
        cache_dir=cache_dir,
        output_dir=tta_dir,
        device=torch.device("cpu"),
        baseline_preds_dir=base_dir / "native_preds_best",
        enforce_reference_identity=False,
        strict_monai_pin=True,
        val_case_dicts_override=val_dicts,
        allow_synthetic_override=True,
    )
    assert pf_res["preflight_executed"] is True
    assert pf_res["status"] == "PASS"
    assert pf_res["weights_unchanged_verified"] is True
    assert pf_res["identity_path_vs_saved_baseline"]["all_exact_voxel_match"] is True
    assert pf_res["identity_path_vs_saved_baseline"]["max_abs_macro4_dice_diff"] == 0.0
    assert pf_res["rough_41scan_estimate"]["is_guaranteed"] is False

    # 3. Run full opt-in eval + predeclared Baseline vs TTA comparison + native geometry check
    ev_res = run_swin_unetr_mirror_tta_eval_v2(
        config=cfg_on,
        checkpoint_path=ckpt_path,
        data_dir=data_dir,
        cache_dir=cache_dir,
        output_dir=tta_dir,
        device=torch.device("cpu"),
        baseline_eval_json_path=base_eval_json,
        baseline_preds_dir=base_dir / "native_preds_best",
        verify_identity_first_n_scans=1,
        save_predictions=True,
        enforce_reference_identity=False,
        strict_monai_pin=True,
        val_case_dicts_override=val_dicts,
        allow_synthetic_override=True,
    )
    assert ev_res["full_eval_executed"] is True
    assert ev_res["outer_test_locked"] is True
    assert ev_res["weights_unchanged_verified"] is True
    assert ev_res["n_scans_evaluated"] == 2
    assert ev_res["tta_eval"]["weights_sha256"] == expected_w_sha

    # Verify saved native predictions preserve exact native MRI shape, affine, and 0-4 integer labels
    for vd in val_dicts:
        cid = vd["case_id"]
        ref_nii = nib.load(vd["label"])
        tta_nii = nib.load(str(tta_dir / "native_preds_tta8" / f"{cid}_pred.nii.gz"))
        assert tta_nii.shape == ref_nii.shape
        assert np.allclose(tta_nii.affine, ref_nii.affine, rtol=0.0, atol=1e-4)
        uniq = set(np.unique(np.asarray(tta_nii.dataobj)).tolist())
        assert uniq.issubset({0, 1, 2, 3, 4})

    # Verify predeclared comparison structure
    comp = ev_res["comparison"]
    assert comp is not None
    assert comp["outer_test_locked"] is True
    assert "dice_all_delta" in comp["headline_macro_4"]
    assert "dice_present_ref_delta" in comp["headline_macro_4"]
    assert "defined_only_hd95_baseline_counts" in comp["per_region_comparison"]["ET"]
    assert "penalized_hd95_delta_mm" in comp["per_region_comparison"]["ET"]
    assert "empty_ref_fp_delta_voxels" in comp["per_region_comparison"]["RC"]
    assert "top_5_regressions" in comp["scan_level_extremes"]
    assert "top_5_improvements" in comp["scan_level_extremes"]

    # Verify comparator flags unexpected difference cleanly when prediction is altered
    ref_0 = nib.load(val_dicts[0]["label"])
    altered_arr = np.full(ref_0.shape, 3, dtype=np.uint8)
    altered_chk = compare_native_prediction_against_saved_baseline_v2(
        case_id=val_dicts[0]["case_id"],
        patient_id=val_dicts[0]["patient_id"],
        identity_pred_nii=nib.Nifti1Image(altered_arr, ref_0.affine),
        ref_native_nii=ref_0,
        baseline_pred_path=base_dir / "native_preds_best" / f"{val_dicts[0]['case_id']}_pred.nii.gz",
    )
    assert altered_chk["unexpected_difference_flagged"] is True

    # Confirm baseline directory remained 100% byte-for-byte immutable
    base_hashes_after = {
        str(p.relative_to(base_dir)): compute_file_sha256(p) for p in sorted(base_dir.rglob("*")) if p.is_file()
    }
    assert base_hashes_after == base_hashes_before


def test_kaggle_tta_notebook_hygiene_and_helper_signatures() -> None:
    assert TTA_NOTEBOOK_PATH.is_file(), f"Missing TTA notebook: {TTA_NOTEBOOK_PATH}"
    nb = json.loads(TTA_NOTEBOOK_PATH.read_text(encoding="utf-8"))

    helper_modules = {
        "src.cranovision.training.swin_unetr_mirror_tta_v2": swin_unetr_mirror_tta_v2,
        "src.cranovision.training.swin_unetr_fold0_v2": swin_unetr_fold0_v2,
        "src.cranovision.training.pilot_train_v2": pilot_train_v2,
    }
    imported_callables: Dict[str, Any] = {}
    code_sources: List[str] = []

    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        assert cell.get("outputs") == [], f"TTA notebook cell {idx} must have 0 outputs."
        assert cell.get("execution_count") is None, f"TTA notebook cell {idx} must have execution_count=None."
        src = "".join(cell["source"])
        code_sources.append(src)
        tree = ast.parse(src, filename=f"tta_cell_{idx}")
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module in helper_modules:
                mod = helper_modules[node.module]
                for alias in node.names:
                    obj = getattr(mod, alias.name)
                    if callable(obj):
                        imported_callables[alias.asname or alias.name] = obj

    full_src = "\n".join(code_sources)
    assert "RUN_PREFLIGHT_2SCAN: bool = False" in full_src
    assert "RUN_FULL_TTA_EVAL: bool = False" in full_src
    assert 'MONAI_PACKAGE_PIN = "monai==1.5.2"' in full_src
    assert "PINNED_COMMIT_SHA: str | None = None" in full_src

    verified_calls: List[str] = []
    for idx, src in enumerate(code_sources):
        tree = ast.parse(src, filename=f"tta_cell_{idx}")
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                fname = node.func.id
                if fname in imported_callables:
                    sig = inspect.signature(imported_callables[fname])
                    sig.bind(
                        *[object() for _ in node.args],
                        **{kw.arg: object() for kw in node.keywords if kw.arg is not None},
                    )
                    verified_calls.append(fname)

    expected = {
        "check_monai_version_pin_v2",
        "verify_swin_unetr_output_isolation_v2",
        "_find_brats_cases_root",
        "verify_cohort_against_audited_v2",
        "SwinUNETRMirrorTTAConfigV2",
        "run_swin_unetr_tta_preflight_2scan_v2",
        "run_swin_unetr_mirror_tta_eval_v2",
    }
    assert expected.issubset(set(verified_calls)), f"Missing expected calls: {expected - set(verified_calls)}"
