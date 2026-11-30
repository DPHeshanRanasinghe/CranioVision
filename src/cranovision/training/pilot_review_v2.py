"""
CranioVision Milestone 3B — Review-Only Analysis of Completed Fold 0 Attention
U-Net Development Pilot (v2).

Strictly read-only with respect to recovered Milestone 3A experiment artifacts
and strictly locked against Fold 0 outer-test access.

Design guarantees:
  1. Preserves recovered checkpoints (``best.pt``, ``last.pt``) and JSON reports
     unchanged; verifies SHA-256 integrity against ``download_verification.json``,
     ``run_metadata.json``, the approved manifest, and original ``baseline_full``
     Attention U-Net configuration.
  2. Runs ``best.pt`` strictly in inference-only mode (``eval()`` +
     ``torch.no_grad()``) on the 41 Fold 0 inner-validation scans (8 patients)
     using image-only preprocessing (``include_label=False`` in the eval loader;
     reference annotations NEVER enter the prediction pipeline).
  3. Reproduces whole-volume native-space metrics via ``metrics_v2`` and
     compares numerically against saved ``best_val_summary.json``, flagging any
     material discrepancy before drawing conclusions.
  4. Investigates observed pilot weaknesses (NETC present-ref Dice = 0,
     ET-absent FPs, RC-absent FPs) via native-space 5x5 voxel confusion
     matrices, class volume/overlap/presence tables, connected-component sizes,
     and softmax probability summaries — without postprocessing, threshold
     changes, or tuning.
  5. Deterministically selects and renders clear native-space triplanar
     Reference-vs-Prediction MRI overlays plus learning-curve, all-state vs
     present-reference, patient-level, and failure-diagnostic figures strictly
     into private output directories outside Git.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
from nibabel.orientations import aff2axcodes, axcodes2ornt, io_orientation, ornt_transform, apply_orientation
from scipy import ndimage

from ..analysis.dataset_audit_viz import (
    BRATS_LABELS,
    _compose_5class_overlay,
    _draw_contours,
    _window_mri_volume,
    select_focus_slice_coords,
)
from ..data.labels_v2 import (
    CLASS_CODES_V2,
    LABEL_SCHEMA_VERSION,
    NUM_CLASSES_V2,
    REGION_COLORS_V2,
    validate_raw_labels,
)
from ..data.loaders_v2 import build_eval_loader_v2
from ..data.patient_splits import DEFAULT_MANIFEST_PATH
from ..data.preprocessing_v2 import (
    LABEL_DTYPE_V2,
    MODALITY_ORDER_V2,
    PreprocessConfigV2,
    load_case_v2,
    load_verified_manifest_v2,
    preprocess_loaded_case,
    resolve_case_paths_v2,
    restore_label_to_native_nifti,
    restore_to_native,
)
from ..inference.sliding_window_v2 import (
    SlidingWindowConfigV2,
    compute_window_starts_1d,
    make_blend_weight_3d,
    sliding_window_infer_v2,
)
from .metrics_v2 import (
    AUXILIARY_REGIONS_V2,
    PRIMARY_REGIONS_V2,
    aggregate_cohort_metrics_v2,
    evaluate_case_v2,
)
from .pilot_train_v2 import SELECTION_METRIC_NAME
from .smoke_test_v2 import (
    ATTENTION_UNET_PRESETS_V2,
    build_attention_unet_v2,
    canonicalize_model_architecture_v2,
    count_model_parameters_v2,
)

PILOT_REVIEW_V2_VERSION = "cranovision_fold0_review_v2.0.0"
EXPECTED_TRAINING_SOURCE_COMMIT = "0c01939f455c95ba7e19b42e66233a332769caa5"
MODALITY_DISPLAY_NAMES_V2: Dict[str, str] = {
    "t1n": "T1n (Pre-contrast T1w)",
    "t1c": "T1c (Post-contrast T1w)",
    "t2w": "T2w (T2-weighted)",
    "t2f": "T2-FLAIR (T2f)",
}


def _sha256_file(path: Path) -> Tuple[int, str]:
    h = hashlib.sha256()
    n_bytes = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            n_bytes += len(chunk)
            h.update(chunk)
    return n_bytes, h.hexdigest()


def _connected_component_stats(mask_3d: np.ndarray) -> Dict[str, Any]:
    """Return 26-connected component count and voxel-size summary for a 3D binary mask."""
    b = np.asarray(mask_3d, dtype=np.bool_)
    if not b.any():
        return {
            "n_components": 0,
            "largest_component_voxels": 0,
            "median_component_voxels": 0.0,
            "smallest_component_voxels": 0,
        }
    struct = ndimage.generate_binary_structure(3, 3)  # 26-connected
    labeled, n_comp = ndimage.label(b, structure=struct)
    counts = np.bincount(labeled.ravel())[1:]
    return {
        "n_components": int(n_comp),
        "largest_component_voxels": int(counts.max()),
        "median_component_voxels": float(np.median(counts)),
        "smallest_component_voxels": int(counts.min()),
    }


def _preprocess_config_from_dict(d: Mapping[str, Any]) -> PreprocessConfigV2:
    return PreprocessConfigV2(
        modality_order=tuple(d["modality_order"]),
        target_axcodes=tuple(d["target_axcodes"]),
        target_spacing_mm=tuple(float(x) for x in d["target_spacing_mm"]),
        spacing_tolerance_mm=float(d["spacing_tolerance_mm"]),
        affine_tolerance=float(d["affine_tolerance"]),
        foreground_margin_voxels=int(d["foreground_margin_voxels"]),
        pad_divisor=int(d["pad_divisor"]),
        min_spatial_size=tuple(int(x) for x in d["min_spatial_size"]),
        normalization_eps=float(d["normalization_eps"]),
    )


# ══════════════════════════════════════════════════════════════════════════════
# 1. RECOVERED CHECKPOINT & METADATA VERIFICATION (READ-ONLY)
# ══════════════════════════════════════════════════════════════════════════════

def verify_recovered_pilot_artifacts_v2(
    *,
    recovered_run_dir: Path,
    download_verification_path: Optional[Path] = None,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    expected_training_commit: Optional[str] = EXPECTED_TRAINING_SOURCE_COMMIT,
) -> Dict[str, Any]:
    """
    Read-only verification of recovered Milestone 3A artifacts:
      - Verifies every file listed in ``download_verification.json`` (size + SHA-256).
      - Verifies ``best.pt`` and ``last.pt`` metadata against ``run_metadata.json``,
        ``best_val_summary.json``, ``epoch_history.json``, the approved manifest,
        and the original ``baseline_full`` Attention U-Net specification.
      - Confirms all checkpoint tensors are finite and records pre-review SHA-256
        fingerprints so callers can confirm original artifacts remained unmodified.
    """
    run_dir = Path(recovered_run_dir)
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Recovered pilot run directory not found: {run_dir}")

    issues: List[str] = []
    file_hashes: Dict[str, Dict[str, Any]] = {}

    # 1. Verify download_verification.json if provided
    download_check: Dict[str, Any] = {"checked": False, "source": None, "n_files": 0, "all_matched": None}
    if download_verification_path is not None:
        dv_path = Path(download_verification_path)
        if not dv_path.is_file():
            raise FileNotFoundError(f"download_verification.json not found: {dv_path}")
        dv = json.loads(dv_path.read_text(encoding="utf-8"))
        download_check["checked"] = True
        download_check["source"] = dv.get("source")
        download_check["n_files"] = len(dv.get("files", []))
        all_ok = True
        for entry in dv.get("files", []):
            rel = str(entry["path"])
            fpath = run_dir / rel
            if not fpath.is_file():
                issues.append(f"Missing recovered file listed in download_verification.json: {rel}")
                all_ok = False
                continue
            n_bytes, sha = _sha256_file(fpath)
            bytes_ok = (n_bytes == int(entry["bytes"]))
            sha_ok = (sha == str(entry["sha256"]))
            file_hashes[rel] = {
                "bytes": n_bytes,
                "sha256": sha,
                "expected_bytes": int(entry["bytes"]),
                "expected_sha256": str(entry["sha256"]),
                "bytes_ok": bytes_ok,
                "sha256_ok": sha_ok,
            }
            if not (bytes_ok and sha_ok):
                issues.append(f"Integrity mismatch for {rel}: bytes_ok={bytes_ok}, sha256_ok={sha_ok}")
                all_ok = False
        download_check["all_matched"] = all_ok

    # 2. Load JSON reports & approved manifest
    run_meta_path = run_dir / "run_metadata.json"
    best_val_path = run_dir / "best_val_summary.json"
    hist_path = run_dir / "epoch_history.json"
    for req_p in (run_meta_path, best_val_path, hist_path):
        if not req_p.is_file():
            raise FileNotFoundError(f"Required recovered report missing: {req_p}")
        rel = req_p.relative_to(run_dir).as_posix()
        if rel not in file_hashes:
            nb, sh = _sha256_file(req_p)
            file_hashes[rel] = {"bytes": nb, "sha256": sh}

    run_meta = json.loads(run_meta_path.read_text(encoding="utf-8"))
    best_val = json.loads(best_val_path.read_text(encoding="utf-8"))
    history = json.loads(hist_path.read_text(encoding="utf-8")).get("history", [])
    manifest = load_verified_manifest_v2(manifest_path)

    manifest_ok = (
        run_meta.get("manifest_id") == manifest["manifest_id"]
        and run_meta.get("manifest_structure_sha256") == manifest["manifest_structure_sha256"]
    )
    if not manifest_ok:
        issues.append(
            f"run_metadata manifest mismatch: got ({run_meta.get('manifest_id')}, "
            f"{run_meta.get('manifest_structure_sha256')}) vs approved "
            f"({manifest['manifest_id']}, {manifest['manifest_structure_sha256']})."
        )

    # Verify model architecture against preset definition
    cfg = run_meta.get("config", {})
    preset_name = str(cfg.get("model_preset", ""))
    if preset_name not in ATTENTION_UNET_PRESETS_V2:
        issues.append(f"Unknown model_preset in run_metadata.json: {preset_name!r}")
        expected_arch = None
    else:
        expected_arch = canonicalize_model_architecture_v2(ATTENTION_UNET_PRESETS_V2[preset_name].to_dict())
        actual_arch = canonicalize_model_architecture_v2(cfg.get("model_architecture") or {})
        if actual_arch != expected_arch:
            issues.append("run_metadata model_architecture does not match ATTENTION_UNET_PRESETS_V2 preset.")

    if expected_training_commit is not None:
        meta_commit = run_meta.get("code_provenance", {}).get("git_commit")
        if meta_commit != expected_training_commit:
            issues.append(
                f"run_metadata git_commit {meta_commit!r} != expected {expected_training_commit!r}."
            )
        if run_meta.get("code_provenance", {}).get("git_is_dirty") is not False:
            issues.append("run_metadata indicates dirty git repository during training.")

    if run_meta.get("outer_test_locked") is not True or cfg.get("outer_test_locked") is not True:
        issues.append("run_metadata does not confirm outer_test_locked=True.")

    # Verify history length and best_val consistency
    if len(history) != int(run_meta.get("epochs_completed", -1)):
        issues.append(
            f"epoch_history length ({len(history)}) != run_metadata.epochs_completed ({run_meta.get('epochs_completed')})."
        )
    if int(best_val.get("best_epoch", -1)) != int(run_meta.get("best_epoch", -2)):
        issues.append(
            f"best_val_summary best_epoch ({best_val.get('best_epoch')}) != run_metadata.best_epoch ({run_meta.get('best_epoch')})."
        )
    if not math.isclose(
        float(best_val.get("selection_score", float("nan"))),
        float(run_meta.get("best_selection_score", float("nan"))),
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        issues.append("best_val_summary selection_score differs from run_metadata.best_selection_score.")

    # 3. Inspect both checkpoints read-only
    ckpt_reports: Dict[str, Dict[str, Any]] = {}
    loaded_state_dicts: Dict[str, Dict[str, torch.Tensor]] = {}
    for ck_name in ("best.pt", "last.pt"):
        ck_path = run_dir / "checkpoints" / ck_name
        if not ck_path.is_file():
            issues.append(f"Missing checkpoint: checkpoints/{ck_name}")
            continue
        rel = f"checkpoints/{ck_name}"
        if rel not in file_hashes:
            nb, sh = _sha256_file(ck_path)
            file_hashes[rel] = {"bytes": nb, "sha256": sh}

        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        sd = ck.get("model_state_dict", {})
        loaded_state_dicts[ck_name] = sd
        all_finite = bool(len(sd) > 0 and all(bool(torch.isfinite(t).all().item()) for t in sd.values()))
        n_state_elems = int(sum(int(t.numel()) for t in sd.values()))

        # Instantiate expected architecture on CPU to verify exact state_dict keys & shapes
        arch_load_ok = False
        param_counts = None
        if preset_name in ATTENTION_UNET_PRESETS_V2:
            probe_model = build_attention_unet_v2(ATTENTION_UNET_PRESETS_V2[preset_name])
            param_counts = count_model_parameters_v2(probe_model)
            try:
                probe_model.load_state_dict(sd, strict=True)
                arch_load_ok = True
            except Exception as exc:
                issues.append(f"{ck_name} failed strict state_dict load into {preset_name}: {exc}")

        cfg_matches = (ck.get("config") == cfg)
        commit_matches = (
            expected_training_commit is None or ck.get("git_commit") == expected_training_commit
        )
        manifest_ck_ok = (
            ck.get("manifest_id") == manifest["manifest_id"]
            and ck.get("manifest_structure_sha256") == manifest["manifest_structure_sha256"]
        )
        source_sha_ok = (
            ck.get("code_provenance", {}).get("combined_source_sha256")
            == run_meta.get("code_provenance", {}).get("combined_source_sha256")
        )
        schema_ok = (
            ck.get("checkpoint_schema_version") == "cranovision_ckpt_v2.0.0"
            and int(ck.get("in_channels", -1)) == 4
            and int(ck.get("out_channels", -1)) == 5
            and ck.get("label_schema_version") == LABEL_SCHEMA_VERSION
        )
        if not all_finite:
            issues.append(f"{ck_name} contains non-finite tensor values.")
        if not cfg_matches:
            issues.append(f"{ck_name} config does not match run_metadata.json config.")
        if not commit_matches:
            issues.append(f"{ck_name} git_commit {ck.get('git_commit')!r} != {expected_training_commit!r}.")
        if not manifest_ck_ok:
            issues.append(f"{ck_name} manifest_id/SHA-256 mismatch against approved manifest.")
        if not source_sha_ok:
            issues.append(f"{ck_name} combined_source_sha256 mismatch against run_metadata.json.")
        if not schema_ok:
            issues.append(f"{ck_name} schema/channel/label_schema validation failed.")
        if param_counts is not None and param_counts["total"] != int(
            run_meta.get("model_parameters", {}).get("total", -1)
        ):
            issues.append(
                f"{ck_name} parameter count {param_counts['total']} != run_metadata {run_meta.get('model_parameters', {}).get('total')}."
            )

        extra = ck.get("extra", {}) or {}
        ckpt_reports[ck_name] = {
            "path": str(ck_path),
            "sha256": file_hashes[rel]["sha256"],
            "bytes": file_hashes[rel]["bytes"],
            "checkpoint_schema_version": ck.get("checkpoint_schema_version"),
            "saved_at_utc": ck.get("saved_at_utc"),
            "epoch": int(ck.get("epoch", -1)),
            "step": int(ck.get("step", -1)),
            "seed": int(ck.get("seed", -1)),
            "in_channels": int(ck.get("in_channels", -1)),
            "out_channels": int(ck.get("out_channels", -1)),
            "label_schema_version": ck.get("label_schema_version"),
            "git_commit": ck.get("git_commit"),
            "manifest_id": ck.get("manifest_id"),
            "manifest_structure_sha256": ck.get("manifest_structure_sha256"),
            "best_epoch_in_extra": extra.get("best_epoch"),
            "best_selection_score_in_extra": extra.get("best_selection_score"),
            "n_state_dict_tensors": len(sd),
            "total_state_dict_elements": n_state_elems,
            "model_parameters": param_counts,
            "all_tensors_finite": all_finite,
            "strict_architecture_load_ok": arch_load_ok,
            "config_matches_run_metadata": cfg_matches,
            "manifest_matches_approved": manifest_ck_ok,
            "source_sha256_matches_run_metadata": source_sha_ok,
        }

    best_vs_last_max_abs_diff: Optional[float] = None
    if "best.pt" in loaded_state_dicts and "last.pt" in loaded_state_dicts:
        sd_b = loaded_state_dicts["best.pt"]
        sd_l = loaded_state_dicts["last.pt"]
        if set(sd_b.keys()) == set(sd_l.keys()):
            best_vs_last_max_abs_diff = max(
                float((sd_b[k].float() - sd_l[k].float()).abs().max().item()) for k in sd_b
            )

    fold0 = manifest["folds"][int(cfg.get("fold", 0))]
    return {
        "review_version": PILOT_REVIEW_V2_VERSION,
        "all_verified": len(issues) == 0,
        "issues": issues,
        "recovered_run_dir": str(run_dir),
        "download_verification": download_check,
        "manifest": {
            "manifest_id": manifest["manifest_id"],
            "manifest_structure_sha256": manifest["manifest_structure_sha256"],
            "fold": int(cfg.get("fold", 0)),
            "train_patients": len(fold0["train_patients"]),
            "train_cases": len(fold0["train_cases"]),
            "val_patients": len(fold0["val_patients"]),
            "val_cases": len(fold0["val_cases"]),
            "test_patients_locked": len(fold0["test_patients"]),
            "test_cases_locked": len(fold0["test_cases"]),
        },
        "training_provenance": {
            "git_commit": run_meta.get("code_provenance", {}).get("git_commit"),
            "git_is_dirty": run_meta.get("code_provenance", {}).get("git_is_dirty"),
            "combined_source_sha256": run_meta.get("code_provenance", {}).get("combined_source_sha256"),
            "epochs_completed": int(run_meta.get("epochs_completed", -1)),
            "global_step": int(run_meta.get("global_step", -1)),
            "best_epoch": int(run_meta.get("best_epoch", -1)),
            "best_selection_score": float(run_meta.get("best_selection_score", float("nan"))),
            "model_preset": preset_name,
            "model_parameters": run_meta.get("model_parameters"),
            "outer_test_locked": bool(run_meta.get("outer_test_locked")),
        },
        "checkpoints": ckpt_reports,
        "best_vs_last_max_abs_weight_diff": best_vs_last_max_abs_diff,
        "original_file_hashes": file_hashes,
    }


def verify_original_artifacts_unmodified_v2(
    recovered_run_dir: Path,
    baseline_hashes: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    """Confirm that every recovered checkpoint and report file is byte-identical after review."""
    run_dir = Path(recovered_run_dir)
    mismatches: List[str] = []
    for rel, info in baseline_hashes.items():
        p = run_dir / rel
        if not p.is_file():
            mismatches.append(f"Missing after review: {rel}")
            continue
        nb, sh = _sha256_file(p)
        if nb != int(info["bytes"]) or sh != str(info["sha256"]):
            mismatches.append(f"Modified after review: {rel}")
    return {
        "all_unmodified": len(mismatches) == 0,
        "n_files_checked": len(baseline_hashes),
        "mismatches": mismatches,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 2. INFERENCE-ONLY INNER-VALIDATION REPRODUCTION & DIAGNOSTICS (OUTER TEST LOCKED)
# ══════════════════════════════════════════════════════════════════════════════

def reproduce_inner_validation_review_v2(
    *,
    checkpoint_path: Path,
    run_metadata: Mapping[str, Any],
    data_dir: Path,
    output_dir: Path,
    device: torch.device,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    cache_dir: Optional[Path] = None,
    partition: str = "val",
    use_amp_override: Optional[bool] = None,
    save_predictions: bool = True,
    case_dicts_override: Optional[Sequence[Mapping[str, Any]]] = None,
    allow_synthetic_override: bool = False,
) -> Dict[str, Any]:
    """
    Load ``best.pt`` strictly for inference-only evaluation on Fold 0 inner
    validation (``partition='val'``), restoring predictions and softmax
    probabilities to native NIfTI space before scoring against ``*-seg.nii``.

    Guarantees:
      - Unconditionally refuses ``partition != 'val'`` (outer test stays locked).
      - Uses ``include_label=False`` in ``build_eval_loader_v2`` so reference
        annotations NEVER enter preprocessing or the model forward pass.
      - Computes per-case metrics, native-space 5x5 voxel confusion matrices,
        connected-component sizes, and post-hoc probability diagnostics.
    """
    if partition != "val":
        raise ValueError(
            f"Outer-test predictions are LOCKED during Milestone 3B review "
            f"(got partition={partition!r}; only 'val' is allowed)."
        )

    cfg = run_metadata["config"]
    fold = int(cfg["fold"])
    preset_name = str(cfg["model_preset"])
    if preset_name not in ATTENTION_UNET_PRESETS_V2:
        raise ValueError(f"Unknown model_preset in run_metadata: {preset_name!r}")

    pp_cfg = _preprocess_config_from_dict(cfg["preprocess_config"])
    sw_d = cfg["sliding_window"]
    use_amp_eff = (
        bool(use_amp_override and device.type == "cuda")
        if use_amp_override is not None
        else bool(cfg.get("use_amp", True) and device.type == "cuda")
    )
    sw_cfg = SlidingWindowConfigV2(
        roi_size=tuple(int(x) for x in sw_d["roi_size"]),
        overlap=float(sw_d["overlap"]),
        blend_mode=str(sw_d["blend_mode"]),
        sw_batch_size=int(sw_d["sw_batch_size"]),
        use_amp=use_amp_eff,
    )
    seed = int(cfg["seed"])
    n_bootstrap = int(cfg.get("val_n_bootstrap", 500))

    # Build strict manifest-validated IMAGE-ONLY eval loader (include_label=False)
    allowed_val_cases: Optional[set] = None
    if not allow_synthetic_override:
        manifest = load_verified_manifest_v2(manifest_path)
        f0 = manifest["folds"][fold]
        allowed_val_cases = set(f0["val_cases"])
        locked_test_cases = set(f0["test_cases"])
        assert allowed_val_cases.isdisjoint(locked_test_cases)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = output_dir / "predictions"
    if save_predictions:
        pred_dir.mkdir(parents=True, exist_ok=True)
    eff_cache_dir = Path(cache_dir) if cache_dir is not None else (output_dir / "preproc_cache")
    eff_cache_dir.mkdir(parents=True, exist_ok=True)

    val_loader, _ = build_eval_loader_v2(
        fold=fold,
        partition="val",
        manifest_path=manifest_path,
        data_dir=data_dir,
        include_label=False,  # Reference annotations NEVER enter inference loader
        num_workers=0,
        pin_memory=False,
        preprocess_config=pp_cfg,
        cache_mode="disk",
        cache_dir=eff_cache_dir,
        seed=seed,
        case_dicts_override=case_dicts_override,
        allow_synthetic_override=allow_synthetic_override,
    )

    # Load model weights strictly for eval-mode inference
    ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = build_attention_unet_v2(ATTENTION_UNET_PRESETS_V2[preset_name]).to(device)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    t0 = time.perf_counter()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    case_results: List[Dict[str, Any]] = []
    case_diagnostics: List[Dict[str, Any]] = []
    pooled_confusion = np.zeros((NUM_CLASSES_V2, NUM_CLASSES_V2), dtype=np.int64)

    with torch.no_grad():
        for idx, batch in enumerate(val_loader):
            if batch["partition"][0] != "val":
                raise ValueError(f"Forbidden partition in review loader: {batch['partition'][0]!r}")
            if "label" in batch and batch["label"] is not None:
                raise RuntimeError("Reference label unexpectedly present in image-only inference batch.")
            cid = str(batch["case_id"][0])
            pid = str(batch["patient_id"][0])
            if allowed_val_cases is not None and cid not in allowed_val_cases:
                raise ValueError(f"Case {cid!r} is not in Fold {fold} inner-validation set.")

            record = batch["record"][0]
            pp_img = batch["image"]  # (1, 4, D, H, W)
            t_case = time.perf_counter()

            # 1. Image-only sliding-window inference
            infer_res = sliding_window_infer_v2(model, pp_img, config=sw_cfg, device=device)
            pred_native_nii = restore_label_to_native_nifti(infer_res["pred_labels_pp"], record)
            pred_native = np.asarray(pred_native_nii.dataobj).astype(LABEL_DTYPE_V2, copy=False)
            validate_raw_labels(pred_native, context=f"review_pred:{cid}")

            probs_pp = infer_res["probabilities"][0].detach().cpu().numpy().astype(np.float32, copy=False)
            probs_native = restore_to_native(probs_pp, record, is_label=False)  # (5, X, Y, Z)
            # Outside foreground crop box, restore_to_native fills 0; set BG prob to 1.0 there
            prob_sum = probs_native.sum(axis=0)
            outside_crop = prob_sum < 0.5
            if np.any(outside_crop):
                probs_native[0, outside_crop] = 1.0

            pred_path_str: Optional[str] = None
            if save_predictions:
                pred_path = pred_dir / f"{cid}_pred_native.nii.gz"
                nib.save(pred_native_nii, str(pred_path))
                pred_path_str = str(pred_path)

            # 2. Post-hoc reference loading (strictly AFTER prediction is complete)
            cpaths = resolve_case_paths_v2(Path(data_dir) / cid, cid, require_label=True)
            ref_nii = nib.load(str(cpaths["seg"]))
            ref_native = np.rint(np.asarray(ref_nii.dataobj)).astype(LABEL_DTYPE_V2)
            validate_raw_labels(ref_native, context=f"review_ref:{cid}")

            # Verify native geometry consistency between prediction and reference
            if tuple(pred_native.shape) != tuple(ref_native.shape):
                raise ValueError(
                    f"[{cid}] Restored pred shape {pred_native.shape} != ref shape {ref_native.shape}."
                )
            affine_diff = float(np.max(np.abs(pred_native_nii.affine - ref_nii.affine)))
            if affine_diff > 1e-4:
                raise ValueError(f"[{cid}] Restored pred affine differs from ref affine by {affine_diff:.3g}.")

            spacing = tuple(float(z) for z in pred_native_nii.header.get_zooms()[:3])
            axcodes = "".join(aff2axcodes(pred_native_nii.affine))
            vox_cm3 = (spacing[0] * spacing[1] * spacing[2]) / 1000.0

            # 3. Exact v2 metric evaluation
            cr = evaluate_case_v2(
                pred_native,
                ref_native,
                case_id=cid,
                patient_id=pid,
                spacing_mm=spacing,
            )
            case_results.append(cr)

            # 4. Native-space 5x5 confusion matrix
            flat_idx = ref_native.astype(np.int64).ravel() * NUM_CLASSES_V2 + pred_native.astype(np.int64).ravel()
            cm = np.bincount(flat_idx, minlength=NUM_CLASSES_V2 * NUM_CLASSES_V2).reshape(
                NUM_CLASSES_V2, NUM_CLASSES_V2
            )
            pooled_confusion += cm

            # 5. Per-class volumes, overlaps, components & probability diagnostics
            class_stats: Dict[str, Dict[str, Any]] = {}
            for cls_i in range(NUM_CLASSES_V2):
                code = CLASS_CODES_V2[cls_i]
                ref_m = (ref_native == cls_i)
                pred_m = (pred_native == cls_i)
                ref_v = int(cm[cls_i, :].sum())
                pred_v = int(cm[:, cls_i].sum())
                inter_v = int(cm[cls_i, cls_i])
                entry: Dict[str, Any] = {
                    "ref_voxels": ref_v,
                    "ref_cm3": round(ref_v * vox_cm3, 4),
                    "pred_voxels": pred_v,
                    "pred_cm3": round(pred_v * vox_cm3, 4),
                    "overlap_voxels": inter_v,
                    "fp_voxels": int(pred_v - inter_v),
                    "fn_voxels": int(ref_v - inter_v),
                }
                if cls_i > 0:
                    entry["pred_components"] = _connected_component_stats(pred_m)
                    entry["ref_components"] = _connected_component_stats(ref_m)
                    entry["pred_breakdown_within_ref"] = {
                        CLASS_CODES_V2[j]: int(cm[cls_i, j]) for j in range(NUM_CLASSES_V2)
                    }
                    entry["ref_breakdown_within_pred"] = {
                        CLASS_CODES_V2[j]: int(cm[j, cls_i]) for j in range(NUM_CLASSES_V2)
                    }
                    if ref_v > 0:
                        entry["mean_probs_on_ref"] = {
                            CLASS_CODES_V2[j]: round(float(probs_native[j, ref_m].mean()), 6)
                            for j in range(NUM_CLASSES_V2)
                        }
                        entry["max_own_prob_on_ref"] = round(float(probs_native[cls_i, ref_m].max()), 6)
                        entry["p95_own_prob_on_ref"] = round(
                            float(np.percentile(probs_native[cls_i, ref_m], 95)), 6
                        )
                    else:
                        entry["mean_probs_on_ref"] = None
                        entry["max_own_prob_on_ref"] = None
                        entry["p95_own_prob_on_ref"] = None
                    if pred_v > 0:
                        entry["mean_own_prob_on_pred"] = round(float(probs_native[cls_i, pred_m].mean()), 6)
                        entry["max_own_prob_on_pred"] = round(float(probs_native[cls_i, pred_m].max()), 6)
                    else:
                        entry["mean_own_prob_on_pred"] = None
                        entry["max_own_prob_on_pred"] = None
                class_stats[code] = entry

            # Compact per-region metrics dictionary for downstream tables/selection
            regions_flat: Dict[str, Dict[str, Any]] = {}
            for rname in PRIMARY_REGIONS_V2:
                regions_flat[rname] = dict(cr["primary_regions"][rname])
            for rname in AUXILIARY_REGIONS_V2:
                regions_flat[rname] = dict(cr["auxiliary_regions"][rname])

            case_diagnostics.append(
                {
                    "case_id": cid,
                    "patient_id": pid,
                    "native_shape": list(pred_native.shape),
                    "spacing_mm": list(spacing),
                    "axcodes": axcodes,
                    "affine_max_diff": affine_diff,
                    "pred_nifti_path": pred_path_str,
                    "primary_macro_4_dice_all": float(cr["primary_macro_4"]["dice_all"]),
                    "primary_macro_4_dice_present_ref": cr["primary_macro_4"]["dice_present_ref"],
                    "regions": regions_flat,
                    "class_stats": class_stats,
                    "confusion_5x5": cm.tolist(),
                    "eval_mode_enforced": bool(infer_res["eval_mode_enforced"]),
                    "min_voxel_coverage": int(infer_res["min_voxel_coverage"]),
                    "case_seconds": round(time.perf_counter() - t_case, 3),
                }
            )
            del probs_native, probs_pp, infer_res

    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        peak_alloc_mb = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
        peak_res_mb = round(torch.cuda.max_memory_reserved(device) / (1024**2), 2)
    else:
        peak_alloc_mb = None
        peak_res_mb = None

    agg = aggregate_cohort_metrics_v2(case_results, n_bootstrap=n_bootstrap, seed=seed)
    selection_score = float(agg["primary_macro_4"]["dice_all"]["patient_averaged"]["mean"])

    # Per-patient summary rows (matching pilot_train_v2 format + present-ref columns)
    by_pt: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for cr in case_results:
        by_pt[str(cr["patient_id"])].append(cr)

    patient_rows: List[Dict[str, Any]] = []
    for pid in sorted(by_pt.keys()):
        items = by_pt[pid]
        row: Dict[str, Any] = {
            "patient_id": pid,
            "n_visits": len(items),
            "primary_macro_4_dice_all": round(
                float(np.mean([it["primary_macro_4"]["dice_all"] for it in items])), 4
            ),
            "primary_macro_4_dice_present_ref": round(
                float(
                    np.mean(
                        [
                            it["primary_macro_4"]["dice_present_ref"]
                            for it in items
                            if it["primary_macro_4"]["dice_present_ref"] is not None
                        ]
                    )
                ),
                4,
            ),
        }
        for rname in PRIMARY_REGIONS_V2:
            row[f"{rname}_dice_all"] = round(
                float(np.mean([it["primary_regions"][rname]["dice"] for it in items])), 4
            )
            pres = [
                it["primary_regions"][rname]["dice"]
                for it in items
                if it["primary_regions"][rname]["ref_voxels"] > 0
            ]
            row[f"{rname}_dice_present_ref"] = None if not pres else round(float(np.mean(pres)), 4)
        for rname in AUXILIARY_REGIONS_V2:
            row[f"{rname}_dice_all"] = round(
                float(np.mean([it["auxiliary_regions"][rname]["dice"] for it in items])), 4
            )
            pres = [
                it["auxiliary_regions"][rname]["dice"]
                for it in items
                if it["auxiliary_regions"][rname]["ref_voxels"] > 0
            ]
            row[f"{rname}_dice_present_ref"] = None if not pres else round(float(np.mean(pres)), 4)
        patient_rows.append(row)

    per_region_summary: Dict[str, Any] = {}
    for group_key, rnames in (("primary_regions", PRIMARY_REGIONS_V2), ("auxiliary_regions", AUXILIARY_REGIONS_V2)):
        for rname in rnames:
            ra = agg[group_key][rname]
            per_region_summary[rname] = {
                "group": "primary" if group_key == "primary_regions" else "auxiliary",
                "patient_avg_dice_all": ra["dice_all"]["patient_averaged"]["mean"],
                "scan_level_dice_all": ra["dice_all"]["scan_level"]["mean"],
                "patient_avg_dice_present_ref": ra["dice_present_ref"]["patient_averaged"]["mean"],
                "scan_level_dice_present_ref": ra["dice_present_ref"]["scan_level"]["mean"],
                "patient_avg_hd95_defined_mm": ra["hd95_defined_mm"]["patient_averaged"]["mean"],
                "patient_avg_hd95_penalized_mm": ra["hd95_penalized_mm"]["patient_averaged"]["mean"],
                "empty_reference_strata": ra["state_counts"],
            }

    case_scores = [
        {
            "case_id": d["case_id"],
            "patient_id": d["patient_id"],
            "primary_macro_4_dice_all": d["primary_macro_4_dice_all"],
        }
        for d in case_diagnostics
    ]

    return {
        "review_version": PILOT_REVIEW_V2_VERSION,
        "partition": "val",
        "outer_test_locked": True,
        "image_only_inference": True,
        "checkpoint_path": str(checkpoint_path),
        "device": str(device),
        "use_amp_effective": use_amp_eff,
        "selection_metric_name": SELECTION_METRIC_NAME,
        "selection_score": selection_score,
        "n_patients": agg["n_patients"],
        "n_scans": agg["n_scans"],
        "primary_macro_4": agg["primary_macro_4"],
        "per_region_summary": per_region_summary,
        "patient_rows": patient_rows,
        "case_scores": case_scores,
        "case_diagnostics": case_diagnostics,
        "pooled_confusion_5x5": pooled_confusion.tolist(),
        "eval_seconds": round(time.perf_counter() - t0, 3),
        "peak_allocated_mb": peak_alloc_mb,
        "peak_reserved_mb": peak_res_mb,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 3. REPRODUCTION DISCREPANCY COMPARISON
# ══════════════════════════════════════════════════════════════════════════════

def compare_reproduced_vs_saved_v2(
    reproduced: Mapping[str, Any],
    saved_best_val: Mapping[str, Any],
    *,
    dice_material_tol: float = 1e-3,
    hd95_material_tol_mm: float = 0.5,
) -> Dict[str, Any]:
    """
    Compare reproduced Fold 0 inner-validation metrics against the saved Kaggle
    ``best_val_summary.json`` and highlight any numerical or state-count diffs.
    """
    material_flags: List[str] = []

    def _diff_entry(repro_v: Optional[float], saved_v: Optional[float]) -> Dict[str, Any]:
        if repro_v is None or saved_v is None:
            return {"reproduced": repro_v, "saved": saved_v, "signed_diff": None, "abs_diff": None}
        sd = float(repro_v) - float(saved_v)
        return {
            "reproduced": float(repro_v),
            "saved": float(saved_v),
            "signed_diff": sd,
            "abs_diff": abs(sd),
        }

    # 1. Primary macro-4 comparison
    macro_diffs: Dict[str, Dict[str, Any]] = {}
    for metric_k in ("dice_all", "dice_present_ref", "hd95_defined_mm", "hd95_penalized_mm"):
        macro_diffs[metric_k] = {}
        for agg_k in ("patient_averaged", "scan_level"):
            r_val = reproduced["primary_macro_4"][metric_k][agg_k]["mean"]
            s_val = saved_best_val["primary_macro_4"][metric_k][agg_k]["mean"]
            d = _diff_entry(r_val, s_val)
            macro_diffs[metric_k][agg_k] = d
            tol = dice_material_tol if "dice" in metric_k else hd95_material_tol_mm
            if d["abs_diff"] is not None and d["abs_diff"] > tol:
                material_flags.append(
                    f"primary_macro_4.{metric_k}.{agg_k}.mean abs_diff={d['abs_diff']:.6g} > tol={tol}"
                )

    # 2. Per-region comparison + state counts
    region_diffs: Dict[str, Dict[str, Any]] = {}
    state_count_mismatches: List[Dict[str, Any]] = []
    for rname in PRIMARY_REGIONS_V2 + AUXILIARY_REGIONS_V2:
        rr = reproduced["per_region_summary"][rname]
        sr = saved_best_val["per_region_summary"][rname]
        rd: Dict[str, Any] = {}
        for field_k, tol in (
            ("patient_avg_dice_all", dice_material_tol),
            ("scan_level_dice_all", dice_material_tol),
            ("patient_avg_dice_present_ref", dice_material_tol),
            ("patient_avg_hd95_defined_mm", hd95_material_tol_mm),
            ("patient_avg_hd95_penalized_mm", hd95_material_tol_mm),
        ):
            d = _diff_entry(rr.get(field_k), sr.get(field_k))
            rd[field_k] = d
            if d["abs_diff"] is not None and d["abs_diff"] > tol:
                material_flags.append(f"region.{rname}.{field_k} abs_diff={d['abs_diff']:.6g} > tol={tol}")

        r_sc = rr["empty_reference_strata"]
        s_sc = sr["empty_reference_strata"]
        sc_diffs: Dict[str, Any] = {}
        for ck in (
            "both_present",
            "both_empty",
            "false_positive_empty_ref",
            "false_negative_empty_pred",
            "total_fp_voxels_on_empty_ref",
        ):
            rv, sv = int(r_sc[ck]), int(s_sc[ck])
            sc_diffs[ck] = {"reproduced": rv, "saved": sv, "diff": rv - sv}
            if rv != sv:
                state_count_mismatches.append({"region": rname, "field": ck, "reproduced": rv, "saved": sv})
                if ck != "total_fp_voxels_on_empty_ref":
                    material_flags.append(f"region.{rname}.state_counts.{ck}: reproduced={rv} vs saved={sv}")
        rd["empty_reference_strata_diffs"] = sc_diffs
        region_diffs[rname] = rd

    # 3. Per-case primary_macro_4_dice_all diffs
    saved_cases = {str(c["case_id"]): float(c["primary_macro_4_dice_all"]) for c in saved_best_val.get("case_scores", [])}
    repro_cases = {str(c["case_id"]): float(c["primary_macro_4_dice_all"]) for c in reproduced.get("case_scores", [])}
    if set(saved_cases.keys()) != set(repro_cases.keys()):
        material_flags.append("Case ID sets differ between reproduced and saved best_val_summary.json.")

    case_diffs: List[Dict[str, Any]] = []
    for cid in sorted(set(saved_cases.keys()) & set(repro_cases.keys())):
        sd = repro_cases[cid] - saved_cases[cid]
        case_diffs.append(
            {
                "case_id": cid,
                "reproduced": repro_cases[cid],
                "saved": saved_cases[cid],
                "signed_diff": sd,
                "abs_diff": abs(sd),
            }
        )
    case_diffs_sorted = sorted(case_diffs, key=lambda x: (-x["abs_diff"], x["case_id"]))
    max_case_abs_diff = case_diffs_sorted[0]["abs_diff"] if case_diffs_sorted else 0.0
    mean_case_abs_diff = float(np.mean([c["abs_diff"] for c in case_diffs])) if case_diffs else 0.0

    # 4. Per-patient row diffs
    saved_pts = {str(p["patient_id"]): p for p in saved_best_val.get("patient_rows", [])}
    repro_pts = {str(p["patient_id"]): p for p in reproduced.get("patient_rows", [])}
    patient_diffs: List[Dict[str, Any]] = []
    for pid in sorted(set(saved_pts.keys()) & set(repro_pts.keys())):
        r_m = float(repro_pts[pid]["primary_macro_4_dice_all"])
        s_m = float(saved_pts[pid]["primary_macro_4_dice_all"])
        patient_diffs.append(
            {
                "patient_id": pid,
                "reproduced_macro4": r_m,
                "saved_macro4": s_m,
                "signed_diff": round(r_m - s_m, 6),
                "abs_diff": round(abs(r_m - s_m), 6),
            }
        )

    sel_diff = _diff_entry(reproduced["selection_score"], saved_best_val["selection_score"])
    return {
        "selection_score_diff": sel_diff,
        "primary_macro_4_diffs": macro_diffs,
        "per_region_diffs": region_diffs,
        "state_count_mismatches": state_count_mismatches,
        "case_level_summary": {
            "n_cases_compared": len(case_diffs),
            "max_abs_diff": max_case_abs_diff,
            "mean_abs_diff": mean_case_abs_diff,
            "n_cases_gt_1e4": sum(1 for c in case_diffs if c["abs_diff"] > 1e-4),
            "n_cases_gt_1e3": sum(1 for c in case_diffs if c["abs_diff"] > 1e-3),
            "top_5_largest_case_diffs": case_diffs_sorted[:5],
        },
        "patient_diffs": patient_diffs,
        "tolerances": {
            "dice_material_tol": dice_material_tol,
            "hd95_material_tol_mm": hd95_material_tol_mm,
        },
        "has_material_discrepancy": len(material_flags) > 0,
        "material_discrepancy_flags": material_flags,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 4. QUANTITATIVE WEAKNESS INVESTIGATION (NO POSTPROCESSING / NO TUNING)
# ══════════════════════════════════════════════════════════════════════════════

def analyze_pilot_weaknesses_v2(
    case_diagnostics: Sequence[Mapping[str, Any]],
    pooled_confusion_5x5: Optional[Sequence[Sequence[int]]] = None,
) -> Dict[str, Any]:
    """
    Quantitatively dissect the three observed Milestone 3A pilot weaknesses:
      1. NETC present-reference collapse (volumes, overlap, what NETC voxels are
         predicted as, softmax P(NETC) inside ref NETC, plus empty-ref NETC FPs).
      2. ET false positives on ET-absent scans (volumes, components, reference
         tissue receiving FP ET, softmax P(ET)).
      3. RC false positives on RC-absent scans (volumes, components, reference
         tissue receiving FP RC, softmax P(RC)).

    Strictly observational review — applies zero postprocessing or threshold tuning.
    """
    if pooled_confusion_5x5 is not None:
        cm = np.asarray(pooled_confusion_5x5, dtype=np.int64)
    else:
        cm = np.zeros((NUM_CLASSES_V2, NUM_CLASSES_V2), dtype=np.int64)
        for d in case_diagnostics:
            cm += np.asarray(d["confusion_5x5"], dtype=np.int64)

    row_sums = cm.sum(axis=1, keepdims=True)
    col_sums = cm.sum(axis=0, keepdims=True)
    cm_row_pct = np.divide(
        100.0 * cm, row_sums, out=np.zeros_like(cm, dtype=np.float64), where=(row_sums > 0)
    )
    cm_col_pct = np.divide(
        100.0 * cm, col_sums, out=np.zeros_like(cm, dtype=np.float64), where=(col_sums > 0)
    )

    # 1. NETC-present analysis (ref NETC > 0) + NETC-absent FP analysis
    netc_present_rows: List[Dict[str, Any]] = []
    netc_absent_fp_rows: List[Dict[str, Any]] = []
    netc_ref_pred_totals = {c: 0 for c in CLASS_CODES_V2}

    for d in case_diagnostics:
        ns = d["class_stats"]["NETC"]
        reg = d["regions"]["NETC"]
        if ns["ref_voxels"] > 0:
            bd = ns["pred_breakdown_within_ref"]
            for c in CLASS_CODES_V2:
                netc_ref_pred_totals[c] += int(bd[c])
            netc_present_rows.append(
                {
                    "case_id": d["case_id"],
                    "patient_id": d["patient_id"],
                    "state": reg["state"],
                    "ref_voxels": ns["ref_voxels"],
                    "ref_cm3": ns["ref_cm3"],
                    "pred_voxels": ns["pred_voxels"],
                    "pred_cm3": ns["pred_cm3"],
                    "overlap_voxels": ns["overlap_voxels"],
                    "dice": float(reg["dice"]),
                    "hd95_mm": reg["hd95_mm"],
                    "pred_breakdown_within_ref": bd,
                    "mean_probs_on_ref": ns["mean_probs_on_ref"],
                    "max_p_netc_on_ref": ns["max_own_prob_on_ref"],
                    "p95_p_netc_on_ref": ns["p95_own_prob_on_ref"],
                    "pred_components": ns["pred_components"],
                }
            )
        elif ns["pred_voxels"] > 0:
            netc_absent_fp_rows.append(
                {
                    "case_id": d["case_id"],
                    "patient_id": d["patient_id"],
                    "pred_voxels": ns["pred_voxels"],
                    "pred_cm3": ns["pred_cm3"],
                    "ref_breakdown_within_pred": ns["ref_breakdown_within_pred"],
                    "mean_p_netc_on_pred": ns["mean_own_prob_on_pred"],
                    "max_p_netc_on_pred": ns["max_own_prob_on_pred"],
                    "pred_components": ns["pred_components"],
                }
            )

    netc_present_rows.sort(key=lambda r: (-r["ref_voxels"], r["case_id"]))
    netc_total_ref_vox = sum(netc_ref_pred_totals.values())
    netc_ref_pred_pct = {
        c: (round(100.0 * netc_ref_pred_totals[c] / netc_total_ref_vox, 2) if netc_total_ref_vox > 0 else 0.0)
        for c in CLASS_CODES_V2
    }

    # 2. ET-absent analysis (ref ET == 0)
    et_absent_rows: List[Dict[str, Any]] = []
    et_fp_ref_totals = {c: 0 for c in CLASS_CODES_V2}
    for d in case_diagnostics:
        es = d["class_stats"]["ET"]
        reg = d["regions"]["ET"]
        if es["ref_voxels"] == 0:
            bd = es["ref_breakdown_within_pred"]
            for c in CLASS_CODES_V2:
                et_fp_ref_totals[c] += int(bd[c])
            et_absent_rows.append(
                {
                    "case_id": d["case_id"],
                    "patient_id": d["patient_id"],
                    "state": reg["state"],
                    "pred_voxels": es["pred_voxels"],
                    "pred_cm3": es["pred_cm3"],
                    "dice": float(reg["dice"]),
                    "ref_breakdown_within_pred": bd,
                    "mean_p_et_on_pred": es["mean_own_prob_on_pred"],
                    "max_p_et_on_pred": es["max_own_prob_on_pred"],
                    "pred_components": es["pred_components"],
                }
            )
    et_absent_rows.sort(key=lambda r: (-r["pred_voxels"], r["case_id"]))
    et_fp_total_vox = sum(et_fp_ref_totals.values())
    et_fp_ref_pct = {
        c: (round(100.0 * et_fp_ref_totals[c] / et_fp_total_vox, 2) if et_fp_total_vox > 0 else 0.0)
        for c in CLASS_CODES_V2
    }

    # 3. RC-absent analysis (ref RC == 0)
    rc_absent_rows: List[Dict[str, Any]] = []
    rc_fp_ref_totals = {c: 0 for c in CLASS_CODES_V2}
    for d in case_diagnostics:
        rs = d["class_stats"]["RC"]
        reg = d["regions"]["RC"]
        if rs["ref_voxels"] == 0:
            bd = rs["ref_breakdown_within_pred"]
            for c in CLASS_CODES_V2:
                rc_fp_ref_totals[c] += int(bd[c])
            rc_absent_rows.append(
                {
                    "case_id": d["case_id"],
                    "patient_id": d["patient_id"],
                    "state": reg["state"],
                    "pred_voxels": rs["pred_voxels"],
                    "pred_cm3": rs["pred_cm3"],
                    "dice": float(reg["dice"]),
                    "ref_breakdown_within_pred": bd,
                    "mean_p_rc_on_pred": rs["mean_own_prob_on_pred"],
                    "max_p_rc_on_pred": rs["max_own_prob_on_pred"],
                    "pred_components": rs["pred_components"],
                }
            )
    rc_absent_rows.sort(key=lambda r: (-r["pred_voxels"], r["case_id"]))
    rc_fp_total_vox = sum(rc_fp_ref_totals.values())
    rc_fp_ref_pct = {
        c: (round(100.0 * rc_fp_ref_totals[c] / rc_fp_total_vox, 2) if rc_fp_total_vox > 0 else 0.0)
        for c in CLASS_CODES_V2
    }

    # 4. Overall class volume summary across all scans
    class_volume_summary: Dict[str, Dict[str, Any]] = {}
    for cls_i in range(1, NUM_CLASSES_V2):
        code = CLASS_CODES_V2[cls_i]
        ref_vols = [int(d["class_stats"][code]["ref_voxels"]) for d in case_diagnostics]
        pred_vols = [int(d["class_stats"][code]["pred_voxels"]) for d in case_diagnostics]
        inter_vols = [int(d["class_stats"][code]["overlap_voxels"]) for d in case_diagnostics]
        ref_pos_vols = [v for v in ref_vols if v > 0]
        pred_pos_vols = [v for v in pred_vols if v > 0]
        class_volume_summary[code] = {
            "n_ref_present_scans": len(ref_pos_vols),
            "n_pred_present_scans": len(pred_pos_vols),
            "total_ref_voxels": int(sum(ref_vols)),
            "total_pred_voxels": int(sum(pred_vols)),
            "total_overlap_voxels": int(sum(inter_vols)),
            "pred_to_ref_volume_ratio": (
                round(sum(pred_vols) / sum(ref_vols), 4) if sum(ref_vols) > 0 else None
            ),
            "median_ref_voxels_when_present": float(np.median(ref_pos_vols)) if ref_pos_vols else 0.0,
            "median_pred_voxels_when_present": float(np.median(pred_pos_vols)) if pred_pos_vols else 0.0,
        }

    return {
        "class_codes": list(CLASS_CODES_V2),
        "pooled_confusion_5x5": cm.tolist(),
        "pooled_confusion_row_pct": np.round(cm_row_pct, 2).tolist(),
        "pooled_confusion_col_pct": np.round(cm_col_pct, 2).tolist(),
        "class_volume_summary": class_volume_summary,
        "netc_failure_analysis": {
            "n_ref_present_scans": len(netc_present_rows),
            "n_both_present_scans": sum(1 for r in netc_present_rows if r["state"] == "both_present"),
            "n_fn_empty_pred_scans": sum(1 for r in netc_present_rows if r["state"] == "false_negative_empty_pred"),
            "n_absent_ref_fp_scans": len(netc_absent_fp_rows),
            "total_ref_netc_voxels": int(netc_total_ref_vox),
            "total_overlap_netc_voxels": int(sum(r["overlap_voxels"] for r in netc_present_rows)),
            "predicted_class_inside_ref_netc_voxels": netc_ref_pred_totals,
            "predicted_class_inside_ref_netc_pct": netc_ref_pred_pct,
            "mean_of_case_max_p_netc_on_ref": (
                round(float(np.mean([r["max_p_netc_on_ref"] for r in netc_present_rows if r["max_p_netc_on_ref"] is not None])), 6)
                if netc_present_rows
                else None
            ),
            "per_scan_ref_present": netc_present_rows,
            "per_scan_absent_ref_fp": netc_absent_fp_rows,
        },
        "et_absent_fp_analysis": {
            "n_et_absent_scans": len(et_absent_rows),
            "n_fp_scans": sum(1 for r in et_absent_rows if r["pred_voxels"] > 0),
            "n_true_negative_scans": sum(1 for r in et_absent_rows if r["pred_voxels"] == 0),
            "total_fp_voxels": int(et_fp_total_vox),
            "median_fp_voxels_among_fp_scans": (
                float(np.median([r["pred_voxels"] for r in et_absent_rows if r["pred_voxels"] > 0]))
                if any(r["pred_voxels"] > 0 for r in et_absent_rows)
                else 0.0
            ),
            "ref_class_receiving_fp_et_voxels": et_fp_ref_totals,
            "ref_class_receiving_fp_et_pct": et_fp_ref_pct,
            "per_scan": et_absent_rows,
        },
        "rc_absent_fp_analysis": {
            "n_rc_absent_scans": len(rc_absent_rows),
            "n_fp_scans": sum(1 for r in rc_absent_rows if r["pred_voxels"] > 0),
            "n_true_negative_scans": sum(1 for r in rc_absent_rows if r["pred_voxels"] == 0),
            "total_fp_voxels": int(rc_fp_total_vox),
            "median_fp_voxels_among_fp_scans": (
                float(np.median([r["pred_voxels"] for r in rc_absent_rows if r["pred_voxels"] > 0]))
                if any(r["pred_voxels"] > 0 for r in rc_absent_rows)
                else 0.0
            ),
            "ref_class_receiving_fp_rc_voxels": rc_fp_ref_totals,
            "ref_class_receiving_fp_rc_pct": rc_fp_ref_pct,
            "per_scan": rc_absent_rows,
        },
    }


# ══════════════════════════════════════════════════════════════════════════════
# 5. DETERMINISTIC OVERLAY CASE SELECTION & TRIPLANAR RENDERING
# ══════════════════════════════════════════════════════════════════════════════

def select_review_overlay_cases_v2(
    case_diagnostics: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """
    Deterministically select inner-validation review overlay examples across all
    required Milestone 3B categories (tie-breaking strictly by ascending ``case_id``):
      1. ``worst_overall``: minimum ``primary_macro_4_dice_all``.
      2. ``median_overall``: index ``len // 2`` in ascending ``primary_macro_4_dice_all``.
      3. ``strong_all4_present``: maximum ``primary_macro_4_dice_all`` among scans
         where all four primary regions (ET, TC, WT, RC) are reference-present
         (avoids empty-region Dice=1.0 inflation; falls back to highest overall
         only if no scan has all 4 primary regions present).
      4. ``netc_fn_largest_ref``: largest reference NETC volume among NETC-present
         scans receiving zero predicted NETC (FN empty-pred failure).
      5. ``netc_disjoint_both_present``: lowest NETC Dice (then largest ref NETC
         volume) among NETC-present scans receiving non-empty predicted NETC.
      6. ``et_absent_fp_largest`` & ``et_absent_fp_median``: largest and median
         FP-ET volume among ET-absent scans with ``pred_ET > 0``.
      7. ``rc_absent_fp_largest`` & ``rc_absent_fp_median``: largest and median
         FP-RC volume among RC-absent scans with ``pred_RC > 0``.
    """
    if not case_diagnostics:
        raise ValueError("case_diagnostics cannot be empty.")

    ordered = sorted(
        case_diagnostics,
        key=lambda d: (float(d["primary_macro_4_dice_all"]), str(d["case_id"])),
    )

    selections: List[Dict[str, Any]] = []

    def _add(
        category: str,
        display_role: str,
        d: Mapping[str, Any],
        *,
        focus_source: str,
        focus_label: Optional[int],
        selection_rule: str,
        mri_sequence: str = "t1c",
    ) -> None:
        selections.append(
            {
                "category": category,
                "display_role": display_role,
                "case_id": str(d["case_id"]),
                "patient_id": str(d["patient_id"]),
                "primary_macro_4_dice_all": float(d["primary_macro_4_dice_all"]),
                "focus_source": focus_source,
                "focus_label": focus_label,
                "mri_sequence": mri_sequence,
                "selection_rule": selection_rule,
            }
        )

    # 1. Worst
    _add(
        "worst_overall",
        "WORST Validation Case",
        ordered[0],
        focus_source="reference",
        focus_label=None,
        selection_rule="Minimum primary_macro_4_dice_all across all 41 inner-validation scans (tie-break: case_id).",
    )
    # 2. Median
    _add(
        "median_overall",
        "MEDIAN Validation Case",
        ordered[len(ordered) // 2],
        focus_source="reference",
        focus_label=None,
        selection_rule="Median index (len // 2) sorted ascending by (primary_macro_4_dice_all, case_id).",
    )
    # 3. Strong (all 4 primary regions reference-present)
    all4_present = [
        d
        for d in case_diagnostics
        if all(int(d["regions"][r]["ref_voxels"]) > 0 for r in PRIMARY_REGIONS_V2)
    ]
    if all4_present:
        strong_case = max(
            all4_present,
            key=lambda d: (float(d["primary_macro_4_dice_all"]), str(d["case_id"])),
        )
        strong_rule = (
            "Maximum primary_macro_4_dice_all among scans where all four primary regions "
            "(ET, TC, WT, RC) are reference-present (avoids both-empty Dice=1.0 inflation)."
        )
    else:
        strong_case = ordered[-1]
        strong_rule = "Maximum primary_macro_4_dice_all overall (fallback: no scan had all 4 primary regions present)."
    _add(
        "strong_all4_present",
        "STRONG Validation Case (All 4 Primary Regions Present)",
        strong_case,
        focus_source="reference",
        focus_label=None,
        selection_rule=strong_rule,
    )

    # 4. NETC-present failures
    netc_fn = [
        d
        for d in case_diagnostics
        if int(d["class_stats"]["NETC"]["ref_voxels"]) > 0
        and int(d["class_stats"]["NETC"]["pred_voxels"]) == 0
    ]
    if netc_fn:
        netc_fn_top = sorted(
            netc_fn,
            key=lambda d: (-int(d["class_stats"]["NETC"]["ref_voxels"]), str(d["case_id"])),
        )[0]
        _add(
            "netc_fn_largest_ref",
            "NETC-Present Failure (Largest Ref NETC, Zero Pred)",
            netc_fn_top,
            focus_source="reference",
            focus_label=1,
            selection_rule="Largest reference NETC voxel volume among NETC-present scans with zero predicted NETC (FN).",
        )

    netc_bp = [
        d
        for d in case_diagnostics
        if int(d["class_stats"]["NETC"]["ref_voxels"]) > 0
        and int(d["class_stats"]["NETC"]["pred_voxels"]) > 0
    ]
    if netc_bp:
        netc_bp_top = sorted(
            netc_bp,
            key=lambda d: (
                float(d["regions"]["NETC"]["dice"]),
                -int(d["class_stats"]["NETC"]["ref_voxels"]),
                str(d["case_id"]),
            ),
        )[0]
        _add(
            "netc_disjoint_both_present",
            "NETC-Present Failure (Disjoint Pred, Dice=0)",
            netc_bp_top,
            focus_source="reference",
            focus_label=1,
            selection_rule="Lowest NETC Dice (tie-break: largest ref NETC volume, case_id) among NETC-present scans with non-empty predicted NETC.",
        )

    # 5. ET-absent false-positive examples
    et_fp = sorted(
        [
            d
            for d in case_diagnostics
            if int(d["class_stats"]["ET"]["ref_voxels"]) == 0
            and int(d["class_stats"]["ET"]["pred_voxels"]) > 0
        ],
        key=lambda d: (int(d["class_stats"]["ET"]["pred_voxels"]), str(d["case_id"])),
    )
    if et_fp:
        largest_et = et_fp[-1]
        _add(
            "et_absent_fp_largest",
            "ET-Absent False Positive (Largest FP Volume)",
            largest_et,
            focus_source="prediction",
            focus_label=3,
            selection_rule="Largest predicted ET voxel volume among ET-absent scans (ref_ET == 0, pred_ET > 0).",
        )
        if len(et_fp) >= 2:
            rem = [d for d in et_fp if d["case_id"] != largest_et["case_id"]]
            med_et = rem[len(rem) // 2]
            _add(
                "et_absent_fp_median",
                "ET-Absent False Positive (Median FP Volume)",
                med_et,
                focus_source="prediction",
                focus_label=3,
                selection_rule="Median predicted ET voxel volume among remaining ET-absent false-positive scans.",
            )

    # 6. RC-absent false-positive examples
    rc_fp = sorted(
        [
            d
            for d in case_diagnostics
            if int(d["class_stats"]["RC"]["ref_voxels"]) == 0
            and int(d["class_stats"]["RC"]["pred_voxels"]) > 0
        ],
        key=lambda d: (int(d["class_stats"]["RC"]["pred_voxels"]), str(d["case_id"])),
    )
    if rc_fp:
        largest_rc = rc_fp[-1]
        _add(
            "rc_absent_fp_largest",
            "RC-Absent False Positive (Largest FP Volume)",
            largest_rc,
            focus_source="prediction",
            focus_label=4,
            selection_rule="Largest predicted RC voxel volume among RC-absent scans (ref_RC == 0, pred_RC > 0).",
        )
        if len(rc_fp) >= 2:
            rem = [d for d in rc_fp if d["case_id"] != largest_rc["case_id"]]
            med_rc = rem[len(rem) // 2]
            _add(
                "rc_absent_fp_median",
                "RC-Absent False Positive (Median FP Volume)",
                med_rc,
                focus_source="prediction",
                focus_label=4,
                selection_rule="Median predicted RC voxel volume among remaining RC-absent false-positive scans.",
            )

    return {
        "selection_policy": (
            "Deterministic inner-validation example selection with ascending case_id tie-breaking. "
            "Reference-guided slice selection is used strictly for post-hoc visual review and never enters inference."
        ),
        "highest_overall_case": {
            "case_id": str(ordered[-1]["case_id"]),
            "patient_id": str(ordered[-1]["patient_id"]),
            "primary_macro_4_dice_all": float(ordered[-1]["primary_macro_4_dice_all"]),
            "ref_ET_voxels": int(ordered[-1]["class_stats"]["ET"]["ref_voxels"]),
            "ref_RC_voxels": int(ordered[-1]["class_stats"]["RC"]["ref_voxels"]),
        },
        "selected_cases": selections,
    }


def plot_review_triplanar_overlay_v2(
    mri_3d: np.ndarray,
    ref_labels_3d: np.ndarray,
    pred_labels_3d: np.ndarray,
    output_path: Path,
    *,
    case_id: str,
    patient_id: str,
    role_label: str,
    mri_sequence: str = "t1c",
    native_shape: Optional[Sequence[int]] = None,
    spacing_mm: Sequence[float] = (1.0, 1.0, 1.0),
    axcodes: str = "LAS",
    focus_source: str = "reference",
    focus_label: Optional[int] = None,
    case_diagnostic: Optional[Mapping[str, Any]] = None,
    checkpoint_label: str = "best.pt (Epoch 9)",
) -> Dict[str, Any]:
    """
    Render a clear native-space Axial / Coronal / Sagittal triplanar MRI overlay
    comparing Reference Annotation (*-seg.nii) vs. Inference-Only Prediction.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    bg = _window_mri_volume(mri_3d)
    guide_mask = ref_labels_3d if focus_source == "reference" else pred_labels_3d
    if focus_label is not None and not np.any(guide_mask == int(focus_label)):
        eff_focus_label = None
    else:
        eff_focus_label = focus_label
    x, y, z = select_focus_slice_coords(guide_mask, focus_label=eff_focus_label)

    focus_cls_txt = (
        f"class {eff_focus_label}:{CLASS_CODES_V2[int(eff_focus_label)]}"
        if eff_focus_label is not None
        else "all foreground"
    )
    slice_basis = (
        f"Reference-guided ({focus_cls_txt}; review-only)"
        if focus_source == "reference"
        else f"Prediction-guided ({focus_cls_txt}; ref absent)"
    )

    shape_use = tuple(int(s) for s in (native_shape or mri_3d.shape))
    sp = tuple(float(s) for s in spacing_mm)
    seq_name = MODALITY_DISPLAY_NAMES_V2.get(mri_sequence.lower(), mri_sequence.upper())

    fig, axes = plt.subplots(2, 3, figsize=(15.0, 10.6), dpi=170, facecolor="#0F172A")
    fig.subplots_adjust(left=0.035, right=0.985, top=0.815, bottom=0.135, wspace=0.06, hspace=0.27)

    views_bg = [bg[:, :, z].T, bg[:, y, :].T, bg[x, :, :].T]
    views_ref = [ref_labels_3d[:, :, z].T, ref_labels_3d[:, y, :].T, ref_labels_3d[x, :, :].T]
    views_pred = [pred_labels_3d[:, :, z].T, pred_labels_3d[:, y, :].T, pred_labels_3d[x, :, :].T]
    vnames = (f"Axial (z={z})", f"Coronal (y={y})", f"Sagittal (x={x})")

    for r, (rlabel, masks, rcol) in enumerate(
        (
            ("ROW 1: REFERENCE ANNOTATION (*-seg.nii) — GROUND TRUTH", views_ref, "#38BDF8"),
            (f"ROW 2: {checkpoint_label.upper()} INFERENCE-ONLY PREDICTION — INNER VAL", views_pred, "#FB7185"),
        )
    ):
        for c in range(3):
            ax = axes[r, c]
            ax.set_facecolor("#000000")
            ax.imshow(
                _compose_5class_overlay(views_bg[c], masks[c], alpha=0.48),
                origin="lower",
                interpolation="nearest",
            )
            _draw_contours(ax, masks[c], linewidth=0.9)
            ax.set_xticks([])
            ax.set_yticks([])
            for spn in ax.spines.values():
                spn.set_edgecolor("#475569")
                spn.set_linewidth(0.9)
            ax.set_title(vnames[c], color="#E2E8F0", fontsize=9.8, fontweight="bold", pad=4)
        fig.text(
            0.5,
            axes[r, 0].get_position().y1 + 0.025,
            f"{rlabel}  |  native slice [x={x}, y={y}, z={z}]",
            ha="center",
            va="bottom",
            color=rcol,
            fontsize=10.2,
            fontweight="bold",
        )

    title_line = f"{role_label}  —  {case_id} (Patient {patient_id})"
    geo_line = (
        f"MRI Underlay: {seq_name}  |  Native Geometry: {shape_use[0]}x{shape_use[1]}x{shape_use[2]} "
        f"@ {sp[0]:.2f}x{sp[1]:.2f}x{sp[2]:.2f} mm ({axcodes})  |  Slice Selection: {slice_basis}"
    )
    fig.text(0.5, 0.972, title_line, ha="center", va="top", color="#FFFFFF", fontsize=12.4, fontweight="bold")
    fig.text(0.5, 0.938, geo_line, ha="center", va="top", color="#CBD5E1", fontsize=9.1)

    if case_diagnostic is not None:
        regs = case_diagnostic["regions"]
        cs = case_diagnostic["class_stats"]
        m4 = float(case_diagnostic["primary_macro_4_dice_all"])
        metrics_line = (
            f"Macro-4 Dice={m4:.3f}  |  "
            f"ET={regs['ET']['dice']:.3f} ({regs['ET']['state']})  "
            f"TC={regs['TC']['dice']:.3f}  WT={regs['WT']['dice']:.3f}  "
            f"RC={regs['RC']['dice']:.3f} ({regs['RC']['state']})  |  "
            f"NETC={regs['NETC']['dice']:.3f} ({regs['NETC']['state']})  SNFH={regs['SNFH']['dice']:.3f}"
        )
        vol_line = (
            f"Native Volumes (Ref -> Pred cm³):  "
            f"NETC {cs['NETC']['ref_cm3']:.2f}->{cs['NETC']['pred_cm3']:.2f} ({cs['NETC']['ref_voxels']}->{cs['NETC']['pred_voxels']} vox)  |  "
            f"SNFH {cs['SNFH']['ref_cm3']:.2f}->{cs['SNFH']['pred_cm3']:.2f}  |  "
            f"ET {cs['ET']['ref_cm3']:.2f}->{cs['ET']['pred_cm3']:.2f} ({cs['ET']['ref_voxels']}->{cs['ET']['pred_voxels']} vox)  |  "
            f"RC {cs['RC']['ref_cm3']:.2f}->{cs['RC']['pred_cm3']:.2f} ({cs['RC']['ref_voxels']}->{cs['RC']['pred_voxels']} vox)"
        )
        fig.text(0.5, 0.906, metrics_line, ha="center", va="top", color="#FDE68A", fontsize=8.8, fontweight="bold")
        fig.text(0.5, 0.088, vol_line, ha="center", va="top", color="#E2E8F0", fontsize=8.5)

    handles = [
        mpatches.Patch(
            facecolor=BRATS_LABELS[i]["hex"],
            edgecolor="#FFFFFF",
            label=BRATS_LABELS[i]["full"],
        )
        for i in (1, 2, 3, 4)
    ]
    leg = fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.012),
        ncol=2,
        frameon=True,
        facecolor="#1E293B",
        edgecolor="#475569",
        fontsize=8.4,
    )
    for t in leg.get_texts():
        t.set_color("#F8FAFC")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=170, facecolor="#0F172A")
    plt.close(fig)

    return {
        "output_path": str(output_path),
        "case_id": case_id,
        "patient_id": patient_id,
        "role_label": role_label,
        "mri_sequence": mri_sequence,
        "slice_xyz": [int(x), int(y), int(z)],
        "slice_basis": slice_basis,
        "native_shape": list(shape_use),
        "spacing_mm": list(sp),
        "axcodes": axcodes,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 6. SUMMARY & DIAGNOSTIC PLOTS FOR MILESTONE 3B REVIEW
# ══════════════════════════════════════════════════════════════════════════════

def plot_review_learning_curves_v2(
    history: Sequence[Mapping[str, Any]],
    output_path: Path,
) -> str:
    """Render 3-panel Milestone 3B learning-curve analysis (loss decomposition, LR vs Macro-4, per-region trajectories)."""
    if not history:
        raise ValueError("history cannot be empty.")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [int(h["epoch"]) + 1 for h in history]
    tr_total = [float(h["train_loss"]) for h in history]
    tr_dice = [float(h["train_dice_loss"]) for h in history]
    tr_ce = [float(h["train_ce_loss"]) for h in history]
    lrs = [float(h["lr"]) for h in history]
    val_macro = [float(h["val_selection_score"]) for h in history]

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2), dpi=170)
    fig.subplots_adjust(left=0.05, right=0.97, top=0.80, bottom=0.14, wspace=0.28)

    # Panel A: Train loss decomposition
    ax = axes[0]
    ax.plot(epochs, tr_total, "-o", color="#1D4ED8", lw=2.2, ms=4.5, label="Total (Dice + CE)")
    ax.plot(epochs, tr_ce, "-s", color="#059669", lw=1.8, ms=4.0, label="CE component")
    ax.plot(epochs, tr_dice, "-^", color="#DC2626", lw=1.8, ms=4.0, label="Soft-Dice component")
    ax.set_xlabel("Epoch (1-indexed)")
    ax.set_ylabel("Mean Training Loss")
    ax.set_title("A. Train Loss Decomposition\n(CE Drops 50%, Soft-Dice Stays ~0.92)", fontweight="bold", fontsize=10)
    ax.set_xticks(epochs)
    ax.grid(alpha=0.35, ls="--")
    ax.legend(fontsize=8.2)

    # Panel B: Val selection score vs LR
    ax = axes[1]
    best_idx = int(np.argmax(val_macro))
    l1 = ax.plot(epochs, val_macro, "-s", color="#0F172A", lw=2.4, ms=5.5, label="Val Primary Macro-4 Dice (all)")
    ax.scatter(
        [epochs[best_idx]],
        [val_macro[best_idx]],
        s=160,
        marker="*",
        color="#EAB308",
        edgecolor="#0F172A",
        zorder=5,
        label=f"Best: ep idx {int(history[best_idx]['epoch'])} ({val_macro[best_idx]:.4f})",
    )
    ax.set_ylim(0.0, 0.85)
    ax.set_xlabel("Epoch (1-indexed)")
    ax.set_ylabel("Patient-Avg Inner-Val Macro-4 Dice")
    ax.set_title("B. Inner-Val Selection Score & Cosine LR\n(Still Rising at Epoch 10 as LR -> 3.4e-6)", fontweight="bold", fontsize=10)
    ax.set_xticks(epochs)
    ax.grid(alpha=0.35, ls="--")
    ax_r = ax.twinx()
    l2 = ax_r.plot(epochs, [lr * 1e4 for lr in lrs], "--", color="#6366F1", lw=1.6, label="LR (x1e-4)")
    ax_r.set_ylabel("Learning Rate (x1e-4)", color="#4F46E5")
    ax_r.tick_params(axis="y", labelcolor="#4F46E5")
    handles1, labels1 = ax.get_legend_handles_labels()
    handles2, labels2 = ax_r.get_legend_handles_labels()
    ax.legend(handles1 + handles2, labels1 + labels2, fontsize=7.8, loc="lower right")

    # Panel C: Per-region trajectories
    ax = axes[2]
    for rname, style in (
        ("WT", "-o"),
        ("SNFH", "--"),
        ("RC", "-s"),
        ("ET", "-^"),
        ("TC", ":"),
        ("NETC", "-d"),
    ):
        vals = [float(h["val_per_region_patient_avg_dice_all"][rname]) for h in history]
        lbl = f"{rname} (all-state*)" if rname == "NETC" else rname
        ax.plot(epochs, vals, style, color=REGION_COLORS_V2[rname], lw=1.9, ms=3.8, label=lbl)
    ax.set_ylim(-0.02, 0.85)
    ax.set_xlabel("Epoch (1-indexed)")
    ax.set_ylabel("Patient-Avg Inner-Val Dice (All Scans)")
    ax.set_title("C. Per-Region Inner-Val Trajectories\n(*NETC All-State Driven by Empty-Ref TNs)", fontweight="bold", fontsize=10)
    ax.set_xticks(epochs)
    ax.grid(alpha=0.35, ls="--")
    ax.legend(fontsize=7.8, ncol=2, loc="upper left")

    fig.suptitle(
        "Milestone 3B Review — Fold 0 Pilot Learning Curves (Inner Validation Holdout ONLY; Outer Test Locked)",
        fontsize=12.0,
        fontweight="bold",
        y=0.96,
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=170)
    plt.close(fig)
    return str(output_path)


def plot_all_vs_present_dice_v2(
    per_region_summary: Mapping[str, Any],
    primary_macro_4: Mapping[str, Any],
    output_path: Path,
) -> str:
    """Compare All-State vs Present-Reference Patient-Avg Dice alongside the 4-state scan breakdown."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    regions = ["Macro-4", "ET", "TC", "WT", "RC", "NETC", "SNFH"]
    all_vals = [float(primary_macro_4["dice_all"]["patient_averaged"]["mean"])] + [
        float(per_region_summary[r]["patient_avg_dice_all"]) for r in regions[1:]
    ]
    pres_vals = [float(primary_macro_4["dice_present_ref"]["patient_averaged"]["mean"])] + [
        0.0 if per_region_summary[r]["patient_avg_dice_present_ref"] is None
        else float(per_region_summary[r]["patient_avg_dice_present_ref"])
        for r in regions[1:]
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 5.6), dpi=170)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.79, bottom=0.14, wspace=0.24)

    # Panel A: Grouped bar chart
    x = np.arange(len(regions))
    w = 0.36
    b1 = ax1.bar(x - w / 2, all_vals, width=w, color="#2563EB", edgecolor="#1E3A8A", label="All-State Dice (incl. empty-ref)")
    b2 = ax1.bar(x + w / 2, pres_vals, width=w, color="#F59E0B", edgecolor="#92400E", label="Present-Reference Dice (ref > 0 only)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax1.axvline(4.5, color="#64748B", ls=":", lw=1.2)
    ax1.text(2.0, 0.90, "Primary Regions", ha="center", fontsize=8.6, color="#334155", fontweight="bold")
    ax1.text(5.5, 0.90, "Auxiliary", ha="center", fontsize=8.6, color="#334155", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(regions, fontweight="bold")
    ax1.set_ylim(0.0, 1.15)
    ax1.set_ylabel("Patient-Averaged Dice (8 Patients)")
    ax1.set_title("A. All-State vs Present-Reference Dice\n(NETC Drops 0.516 -> 0.000 When Empty Refs Excluded)", fontweight="bold", fontsize=10)
    ax1.grid(axis="y", alpha=0.35, ls="--")
    ax1.legend(fontsize=8.1, loc="upper center", ncol=2, frameon=True)

    # Panel B: 4-state stacked horizontal bar across 41 inner-val scans
    r6 = ["ET", "TC", "WT", "RC", "NETC", "SNFH"]
    states = [
        ("both_present", "Both Present", "#10B981"),
        ("both_empty", "Both Empty (TN, Dice=1)", "#38BDF8"),
        ("false_positive_empty_ref", "FP on Empty Ref (Dice=0)", "#EF4444"),
        ("false_negative_empty_pred", "FN on Present Ref (Dice=0)", "#F97316"),
    ]
    y = np.arange(len(r6))
    left = np.zeros(len(r6), dtype=np.float64)
    for sk, slbl, scol in states:
        vals = np.array([int(per_region_summary[r]["empty_reference_strata"][sk]) for r in r6], dtype=np.float64)
        ax2.barh(y, vals, left=left, height=0.58, color=scol, edgecolor="#0F172A", linewidth=0.5, label=slbl)
        for i, v in enumerate(vals):
            if v >= 2:
                ax2.text(left[i] + v / 2.0, y[i], f"{int(v)}", ha="center", va="center", color="#FFFFFF" if sk != "both_empty" else "#0F172A", fontsize=8.5, fontweight="bold")
        left += vals
    ax2.set_yticks(y)
    ax2.set_yticklabels(r6, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 43)
    ax2.set_xlabel("Number of Inner-Validation Scans (Total = 41)")
    ax2.set_title("B. Explicit 4-State Scan Stratification\n(8/9 ET-Absent FPs, 5/5 RC-Absent FPs, 14/17 NETC FNs)", fontweight="bold", fontsize=10)
    ax2.grid(axis="x", alpha=0.35, ls="--")
    ax2.legend(fontsize=7.8, loc="lower right")

    fig.suptitle(
        "Milestone 3B Review — All-State vs Present-Reference Overlap & Empty-Reference Stratification (Inner Val)",
        fontsize=11.8,
        fontweight="bold",
        y=0.96,
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=170)
    plt.close(fig)
    return str(output_path)


def plot_patient_level_review_v2(
    patient_rows: Sequence[Mapping[str, Any]],
    case_diagnostics: Sequence[Mapping[str, Any]],
    output_path: Path,
) -> str:
    """Render per-patient heatmap (Macro-4 + all 6 regions) + per-scan longitudinal spread."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = sorted(patient_rows, key=lambda r: float(r["primary_macro_4_dice_all"]))
    pids = [str(r["patient_id"]) for r in rows]
    ylabels = [f"{r['patient_id']} (n={r['n_visits']})" for r in rows]
    cols = [
        ("primary_macro_4_dice_all", "Macro-4"),
        ("ET_dice_all", "ET"),
        ("TC_dice_all", "TC"),
        ("WT_dice_all", "WT"),
        ("RC_dice_all", "RC"),
        ("NETC_dice_all", "NETC\n(all)"),
        ("NETC_dice_present_ref", "NETC\n(pres)"),
        ("SNFH_dice_all", "SNFH"),
    ]
    mat = np.full((len(rows), len(cols)), np.nan, dtype=np.float64)
    for i, r in enumerate(rows):
        for j, (ck, _) in enumerate(cols):
            if r.get(ck) is not None:
                mat[i, j] = float(r[ck])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, max(5.2, 0.62 * len(rows) + 1.8)), dpi=170, gridspec_kw={"width_ratios": [1.32, 1.0]})
    fig.subplots_adjust(left=0.14, right=0.97, top=0.82, bottom=0.14, wspace=0.40)

    cmap = plt.cm.RdYlGn.copy()
    cmap.set_bad(color="#CBD5E1")
    im = ax1.imshow(mat, vmin=0.0, vmax=1.0, aspect="auto", cmap=cmap)
    for i in range(len(rows)):
        for j in range(len(cols)):
            v = mat[i, j]
            txt = "N/A" if np.isnan(v) else f"{v:.3f}"
            txt_col = "#0F172A" if (np.isnan(v) or 0.25 <= v <= 0.78) else "#FFFFFF"
            ax1.text(j, i, txt, ha="center", va="center", color=txt_col, fontsize=8.4, fontweight="bold")
    ax1.set_xticks(np.arange(len(cols)))
    ax1.set_xticklabels([c[1] for c in cols], fontweight="bold", fontsize=8.6)
    ax1.set_yticks(np.arange(len(rows)))
    ax1.set_yticklabels(ylabels, fontsize=8.8)
    ax1.set_title("A. Patient-Averaged Dice Matrix\n(N/A = Region Absent Across All Patient Visits)", fontweight="bold", fontsize=10)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.036, pad=0.025)
    cbar.set_label("Dice Coefficient", fontsize=8.5, labelpad=8)

    # Panel B: Patient mean + individual scan points (matched top-to-bottom row order with Panel A)
    by_pt: Dict[str, List[float]] = defaultdict(list)
    for d in case_diagnostics:
        by_pt[str(d["patient_id"])].append(float(d["primary_macro_4_dice_all"]))
    y = np.arange(len(rows))
    pt_means = [float(r["primary_macro_4_dice_all"]) for r in rows]
    overall_pt_mean = float(np.mean(pt_means))
    ax2.barh(y, pt_means, height=0.52, color="#93C5FD", edgecolor="#1D4ED8", alpha=0.75, label="Patient mean")
    for i, pid in enumerate(pids):
        pts = by_pt.get(pid, [])
        ax2.scatter(pts, [i] * len(pts), color="#0F172A", s=34, zorder=4, label="Individual visit scan" if i == 0 else None)
    ax2.axvline(overall_pt_mean, color="#DC2626", ls="--", lw=1.5, label=f"8-Patient mean = {overall_pt_mean:.4f}")
    ax2.set_yticks(y)
    ax2.set_yticklabels([r["patient_id"] for r in rows], fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, 1.02)
    ax2.set_xlabel("Primary Macro-4 Dice (All Scans)")
    ax2.set_title("B. Within-Patient Longitudinal Spread\n(41 Scans Clustered Across 8 Patients)", fontweight="bold", fontsize=10)
    ax2.grid(axis="x", alpha=0.35, ls="--")
    ax2.legend(fontsize=8.0, loc="upper right")

    fig.suptitle(
        "Milestone 3B Review — Per-Patient Inner-Validation Performance (Development Pilot; NOT Unbiased Test)",
        fontsize=11.8,
        fontweight="bold",
        y=0.96,
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=170)
    plt.close(fig)
    return str(output_path)


def plot_failure_diagnostics_v2(
    weakness: Mapping[str, Any],
    output_path: Path,
) -> str:
    """Render 3-panel quantitative failure diagnostics: 5x5 confusion, NETC leakage, and ET/RC absent-ref FPs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    codes = list(weakness["class_codes"])
    cm_pct = np.asarray(weakness["pooled_confusion_row_pct"], dtype=np.float64)
    cm_raw = np.asarray(weakness["pooled_confusion_5x5"], dtype=np.int64)

    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.4), dpi=170)
    fig.subplots_adjust(left=0.055, right=0.98, top=0.80, bottom=0.16, wspace=0.30)

    # Panel A: Row-normalized 5x5 native-space voxel confusion matrix
    ax = axes[0]
    im = ax.imshow(cm_pct, vmin=0.0, vmax=100.0, cmap="Blues", aspect="auto")
    for i in range(len(codes)):
        for j in range(len(codes)):
            pct = cm_pct[i, j]
            cnt = cm_raw[i, j]
            cnt_str = f"{cnt/1e6:.1f}M" if cnt >= 1e6 else (f"{cnt/1e3:.1f}k" if cnt >= 1e3 else str(cnt))
            ax.text(
                j,
                i,
                f"{pct:.1f}%\n({cnt_str})",
                ha="center",
                va="center",
                color="#FFFFFF" if pct >= 55.0 else "#0F172A",
                fontsize=7.3,
                fontweight="bold" if i == j else "normal",
            )
    ax.set_xticks(np.arange(len(codes)))
    ax.set_xticklabels(codes, fontweight="bold")
    ax.set_yticks(np.arange(len(codes)))
    ax.set_yticklabels(codes, fontweight="bold")
    ax.set_xlabel("Predicted Class (best.pt)")
    ax.set_ylabel("Reference Class (*-seg.nii)")
    ax.set_title("A. Pooled 5x5 Native Voxel Confusion\n(Row-Normalized % Across 41 Scans)", fontweight="bold", fontsize=9.8)
    fig.colorbar(im, ax=ax, fraction=0.042, pad=0.02, label="Row %")

    # Panel B: What reference NETC voxels are predicted as
    ax = axes[1]
    netc_pct = weakness["netc_failure_analysis"]["predicted_class_inside_ref_netc_pct"]
    netc_vox = weakness["netc_failure_analysis"]["predicted_class_inside_ref_netc_voxels"]
    bar_colors = ["#64748B", "#00E5FF", "#FFD700", "#FF3B30", "#A855F7"]
    vals_b = [float(netc_pct[c]) for c in codes]
    bars = ax.bar(codes, vals_b, color=bar_colors, edgecolor="#0F172A", linewidth=0.7)
    for b, c, v in zip(bars, codes, vals_b):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 1.5,
            f"{v:.1f}%\n({netc_vox[c]:,})",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
        )
    ax.set_ylim(0, max(max(vals_b) + 18, 25))
    ax.set_xlabel("Predicted Class Assigned to Ref-NETC Voxels")
    ax.set_ylabel("% of All Reference NETC Voxels")
    n_netc = weakness["netc_failure_analysis"]["n_ref_present_scans"]
    tot_netc = weakness["netc_failure_analysis"]["total_ref_netc_voxels"]
    ax.set_title(
        f"B. Where Reference NETC Voxels Go\n({n_netc} Scans, {tot_netc:,} Ref Voxels, 0 Overlap)",
        fontweight="bold",
        fontsize=9.8,
    )
    ax.grid(axis="y", alpha=0.35, ls="--")

    # Panel C: Reference tissue receiving ET-absent and RC-absent False Positives
    ax = axes[2]
    et_pct = weakness["et_absent_fp_analysis"]["ref_class_receiving_fp_et_pct"]
    rc_pct = weakness["rc_absent_fp_analysis"]["ref_class_receiving_fp_rc_pct"]
    x = np.arange(len(codes))
    w = 0.36
    b_et = ax.bar(
        x - w / 2,
        [float(et_pct[c]) for c in codes],
        width=w,
        color="#FF3B30",
        edgecolor="#7F1D1D",
        label=f"FP-ET on ET-absent ({weakness['et_absent_fp_analysis']['total_fp_voxels']:,} vox)",
    )
    b_rc = ax.bar(
        x + w / 2,
        [float(rc_pct[c]) for c in codes],
        width=w,
        color="#A855F7",
        edgecolor="#4C1D95",
        label=f"FP-RC on RC-absent ({weakness['rc_absent_fp_analysis']['total_fp_voxels']:,} vox)",
    )
    for bars in (b_et, b_rc):
        for b in bars:
            h = b.get_height()
            if h > 0.5:
                ax.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(codes, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.set_xlabel("True Reference Class at False-Positive Location")
    ax.set_ylabel("% of Absent-Reference False-Positive Voxels")
    ax.set_title("C. Reference Tissue Hit by Absent-Ref FPs\n(ET-Absent 8/9 Scans & RC-Absent 5/5 Scans)", fontweight="bold", fontsize=9.8)
    ax.grid(axis="y", alpha=0.35, ls="--")
    ax.legend(fontsize=7.6, loc="upper right")

    fig.suptitle(
        "Milestone 3B Failure Diagnostics — Native-Space Class Confusion & Absent-Reference False-Positive Anatomy",
        fontsize=12.0,
        fontweight="bold",
        y=0.96,
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=170)
    plt.close(fig)
    return str(output_path)


# ══════════════════════════════════════════════════════════════════════════════
# 7. ZERO-BACKGROUND PREDICTION & BATCHNORM DIAGNOSTIC EXTENSION (READ-ONLY)
# ══════════════════════════════════════════════════════════════════════════════

def audit_all_four_zero_predictions_v2(
    case_diagnostics: Sequence[Mapping[str, Any]],
    data_dir: Path,
) -> Dict[str, Any]:
    """
    Quantify predicted foreground voxels falling inside the **all-four-modality-zero
    MRI region** (``(t1n == 0) & (t1c == 0) & (t2w == 0) & (t2f == 0)``) across all
    inner-validation scans, comparing affected vs. unaffected cases.

    Note: The all-four-zero MRI mask is an operational input-signal mask (voxels
    where all four skull-stripped input MRI channels are identically zero), NOT a
    clinically verified brain mask.
    """
    data_dir = Path(data_dir)
    rows: List[Dict[str, Any]] = []
    for d in case_diagnostics:
        cid = str(d["case_id"])
        pid = str(d["patient_id"])
        pred_path = d.get("pred_nifti_path")
        if not pred_path or not Path(pred_path).is_file():
            raise FileNotFoundError(f"Saved native prediction NIfTI not found for {cid}: {pred_path}")
        pred = np.rint(np.asarray(nib.load(str(pred_path)).dataobj)).astype(LABEL_DTYPE_V2)
        cpaths = resolve_case_paths_v2(data_dir / cid, cid, require_label=False)

        mods: Dict[str, np.ndarray] = {}
        for m in MODALITY_ORDER_V2:
            mods[m] = np.asarray(nib.load(str(cpaths[m])).get_fdata(dtype=np.float32))
        any_nz = np.zeros(pred.shape, dtype=np.bool_)
        for m in MODALITY_ORDER_V2:
            any_nz |= (mods[m] != 0.0)
        all_four_zero = ~any_nz

        nz_coords = np.argwhere(any_nz)
        bmin = nz_coords.min(axis=0)
        bmax = nz_coords.max(axis=0) + 1
        crop_mask = np.zeros(pred.shape, dtype=np.bool_)
        crop_mask[bmin[0] : bmax[0], bmin[1] : bmax[1], bmin[2] : bmax[2]] = True
        zero4_in_crop = all_four_zero & crop_mask

        pred_fg = pred > 0
        z4_pred = all_four_zero & pred_fg
        outside_crop_pred = (~crop_mask) & pred_fg
        by_cls = {
            CLASS_CODES_V2[c]: int(np.count_nonzero(z4_pred & (pred == c)))
            for c in range(1, NUM_CLASSES_V2)
        }
        z4_total = int(np.count_nonzero(z4_pred))
        pred_total = int(np.count_nonzero(pred_fg))

        max_z: Dict[str, float] = {}
        min_z: Dict[str, float] = {}
        has_neg = False
        for m in MODALITY_ORDER_V2:
            arr = mods[m]
            if float(arr.min()) < 0.0:
                has_neg = True
            vals = arr[any_nz]
            mu = float(vals.mean())
            sd = max(float(vals.std()), 1e-8)
            max_z[m] = round((float(vals.max()) - mu) / sd, 3)
            min_z[m] = round((float(vals.min()) - mu) / sd, 3)

        rows.append(
            {
                "case_id": cid,
                "patient_id": pid,
                "primary_macro_4_dice_all": float(d["primary_macro_4_dice_all"]),
                "all_four_zero_pred_voxels": z4_total,
                "all_four_zero_pred_by_class": by_cls,
                "outside_crop_pred_voxels": int(np.count_nonzero(outside_crop_pred)),
                "total_pred_fg_voxels": pred_total,
                "all_four_zero_frac_of_pred": round(z4_total / max(pred_total, 1), 6),
                "crop_shape": [int(x) for x in (bmax - bmin).tolist()],
                "crop_all_four_zero_voxels": int(np.count_nonzero(zero4_in_crop)),
                "crop_all_four_zero_frac": round(
                    float(np.count_nonzero(zero4_in_crop)) / max(float(np.count_nonzero(crop_mask)), 1.0),
                    4,
                ),
                "has_negative_mri": has_neg,
                "nonzero_max_z": max_z,
                "nonzero_min_z": min_z,
            }
        )

    rows.sort(key=lambda r: (-r["all_four_zero_pred_voxels"], r["case_id"]))
    n_affected = sum(1 for r in rows if r["all_four_zero_pred_voxels"] > 0)
    n_unaffected = len(rows) - n_affected
    n_outside_crop = sum(1 for r in rows if r["outside_crop_pred_voxels"] > 0)
    return {
        "mask_definition": (
            "Operational all-four-modality-zero MRI mask: (t1n==0) & (t1c==0) & (t2w==0) & (t2f==0) "
            "in native NIfTI space. Not a clinically verified brain mask."
        ),
        "n_scans_total": len(rows),
        "n_scans_with_all_four_zero_pred": n_affected,
        "n_scans_unaffected_zero_pred": n_unaffected,
        "n_scans_with_outside_crop_pred": n_outside_crop,
        "total_all_four_zero_pred_voxels": int(sum(r["all_four_zero_pred_voxels"] for r in rows)),
        "per_scan": rows,
    }


def inspect_checkpoint_batchnorm_and_zero_probe_v2(
    model: nn.Module,
    device: torch.device,
    *,
    patch_size: Tuple[int, int, int] = (128, 128, 128),
    use_amp: bool = True,
) -> Dict[str, Any]:
    """
    Read-only inspection of all parameters, buffers, ``BatchNorm3d`` running
    statistics, and ``Dropout`` eval states on ``model``, plus a pure all-zeros
    input forward probe in standard ``eval()`` mode (AMP when CUDA + FP32).

    Verifies bit-for-bit preservation of all weights and BatchNorm buffers.
    """
    model.eval()
    bn_before: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    bn_rows: List[Dict[str, Any]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.BatchNorm3d):
            rm = mod.running_mean.detach().cpu().clone()
            rv = mod.running_var.detach().cpu().clone()
            nt = mod.num_batches_tracked.detach().cpu().clone()
            bn_before[name] = (rm, rv, nt)
            w = mod.weight.detach().cpu() if mod.weight is not None else None
            b = mod.bias.detach().cpu() if mod.bias is not None else None
            bn_rows.append(
                {
                    "layer": name,
                    "num_features": int(mod.num_features),
                    "num_batches_tracked": int(nt.item()),
                    "running_mean_min": round(float(rm.min().item()), 5),
                    "running_mean_max": round(float(rm.max().item()), 5),
                    "running_var_min": float(rv.min().item()),
                    "running_var_max": float(rv.max().item()),
                    "n_running_var_lt_1e4": int((rv < 1e-4).sum().item()),
                    "weight_min": None if w is None else round(float(w.min().item()), 5),
                    "weight_max": None if w is None else round(float(w.max().item()), 5),
                    "bias_min": None if b is None else round(float(b.min().item()), 5),
                    "bias_max": None if b is None else round(float(b.max().item()), 5),
                    "all_finite": bool(
                        torch.isfinite(rm).all().item()
                        and torch.isfinite(rv).all().item()
                        and (w is None or torch.isfinite(w).all().item())
                        and (b is None or torch.isfinite(b).all().item())
                    ),
                }
            )

    dropout_layers = [
        (name, bool(mod.training))
        for name, mod in model.named_modules()
        if isinstance(mod, (nn.Dropout, nn.Dropout2d, nn.Dropout3d))
    ]
    all_params_finite = all(bool(torch.isfinite(p).all().item()) for p in model.parameters())
    all_buffers_finite = all(bool(torch.isfinite(b).all().item()) for b in model.buffers())

    # Pure all-zeros probe in eval() mode (dropout strictly OFF)
    zero_probes: Dict[str, Dict[str, Any]] = {}
    modes: List[Tuple[str, bool]] = [("fp32", False)]
    if use_amp and device.type == "cuda":
        modes.insert(0, ("amp", True))

    with torch.no_grad():
        z = torch.zeros((1, len(MODALITY_ORDER_V2), *patch_size), dtype=torch.float32, device=device)
        for tag, amp_flag in modes:
            with torch.amp.autocast("cuda", enabled=amp_flag):
                out = model(z)
            out_f = out.float().cpu()
            finite_out = bool(torch.isfinite(out_f).all().item())
            pred = out_f.argmax(dim=1)[0].numpy()
            total_vox = int(pred.size)
            counts = {CLASS_CODES_V2[c]: int(np.count_nonzero(pred == c)) for c in range(NUM_CLASSES_V2)}
            fg_vox = total_vox - counts["BG"]
            zero_probes[tag] = {
                "patch_size": list(patch_size),
                "use_amp": amp_flag,
                "all_logits_finite": finite_out,
                "total_voxels": total_vox,
                "predicted_fg_voxels": int(fg_vox),
                "predicted_fg_fraction": round(fg_vox / max(total_vox, 1), 6),
                "predicted_counts_by_class": counts,
                "mean_logits_by_class": {
                    CLASS_CODES_V2[c]: round(float(out_f[0, c].mean().item()), 5)
                    for c in range(NUM_CLASSES_V2)
                },
            }

    # Confirm zero buffer mutation
    buffers_unchanged = True
    for name, mod in model.named_modules():
        if isinstance(mod, nn.BatchNorm3d):
            rm0, rv0, nt0 = bn_before[name]
            if not (
                torch.equal(mod.running_mean.detach().cpu(), rm0)
                and torch.equal(mod.running_var.detach().cpu(), rv0)
                and torch.equal(mod.num_batches_tracked.detach().cpu(), nt0)
            ):
                buffers_unchanged = False
                break

    global_min_var = min(bn_rows, key=lambda r: r["running_var_min"]) if bn_rows else None
    global_max_var = max(bn_rows, key=lambda r: r["running_var_max"]) if bn_rows else None
    global_max_abs_mean = (
        max(bn_rows, key=lambda r: max(abs(r["running_mean_min"]), abs(r["running_mean_max"])))
        if bn_rows
        else None
    )

    return {
        "n_batchnorm3d_layers": len(bn_rows),
        "n_dropout_layers": len(dropout_layers),
        "all_dropout_layers_eval": all(not tr for _, tr in dropout_layers),
        "all_parameters_finite": all_params_finite,
        "all_buffers_finite": all_buffers_finite,
        "batchnorm_buffers_unchanged": buffers_unchanged,
        "global_min_running_var": None if global_min_var is None else {
            "layer": global_min_var["layer"],
            "value": global_min_var["running_var_min"],
        },
        "global_max_running_var": None if global_max_var is None else {
            "layer": global_max_var["layer"],
            "value": global_max_var["running_var_max"],
        },
        "global_max_abs_running_mean": None if global_max_abs_mean is None else {
            "layer": global_max_abs_mean["layer"],
            "value": max(abs(global_max_abs_mean["running_mean_min"]), abs(global_max_abs_mean["running_mean_max"])),
        },
        "batchnorm_layers": bn_rows,
        "pure_zero_input_probes": zero_probes,
    }


def trace_zero_background_pipeline_v2(
    *,
    model: nn.Module,
    case_ids: Sequence[str],
    data_dir: Path,
    preprocess_config: PreprocessConfigV2,
    sw_config: SlidingWindowConfigV2,
    device: torch.device,
    include_exploratory_bn_probe: bool = True,
) -> Dict[str, Any]:
    """
    Trace affected and unaffected validation cases step-by-step through:
      1. Raw native NIfTI inputs (at traced all-four-zero coordinates),
      2. Preprocessing (RAS orientation, foreground crop, foreground z-score, padding),
      3. Individual ``128^3`` network sliding windows BEFORE overlap blending,
      4. Gaussian overlap blending & argmax,
      5. Native-space restoration (confirming exact preservation).

    Optionally runs a clearly isolated, read-only exploratory BatchNorm batch-stat
    probe on a deep copy of ``model`` (with all Dropout layers kept strictly in
    ``eval()`` mode and ``momentum=0.0`` so saved buffers are never mutated), while
    asserting the original ``model`` weights and buffers are completely unchanged.
    """
    data_dir = Path(data_dir)
    model.eval()
    bn_snap: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {
        name: (
            mod.running_mean.detach().cpu().clone(),
            mod.running_var.detach().cpu().clone(),
            mod.num_batches_tracked.detach().cpu().clone(),
        )
        for name, mod in model.named_modules()
        if isinstance(mod, nn.BatchNorm3d)
    }
    param_snap = {
        name: p.detach().cpu().clone() for name, p in model.named_parameters()
    }

    probe_model: Optional[nn.Module] = None
    probe_dropouts_eval: Optional[bool] = None
    if include_exploratory_bn_probe:
        probe_model = copy.deepcopy(model).to(device)
        probe_model.eval()
        for mod in probe_model.modules():
            if isinstance(mod, nn.BatchNorm3d):
                mod.train()
                mod.momentum = 0.0
        probe_dropouts_eval = all(
            not mod.training
            for mod in probe_model.modules()
            if isinstance(mod, (nn.Dropout, nn.Dropout2d, nn.Dropout3d))
        )
        if not probe_dropouts_eval:
            raise RuntimeError("Exploratory BN probe must keep all Dropout layers in eval() mode.")

    roi = tuple(int(s) for s in sw_config.roi_size)
    use_amp_eff = bool(sw_config.use_amp and device.type == "cuda")
    blend_w = make_blend_weight_3d(
        roi, blend_mode=sw_config.blend_mode, sigma_scale=sw_config.sigma_scale, device=device
    )

    traced_cases: List[Dict[str, Any]] = []
    for cid in case_ids:
        cpaths = resolve_case_paths_v2(data_dir / cid, cid, require_label=True)
        # Image-only load & preprocessing (reference NEVER enters inference)
        loaded = load_case_v2(cpaths, case_id=cid, include_label=False)
        pp = preprocess_loaded_case(loaded, include_label=False, config=preprocess_config)
        img = pp.image  # (4, D, H, W)
        fg_pp = pp.foreground_mask  # (D, H, W)
        zero4_pp = ~fg_pp
        rec = pp.record
        ip = rec["image_pipeline"]
        pb = [int(v) for v in ip["padding"]["pad_before"]]
        pa = [int(v) for v in ip["padding"]["pad_after"]]
        cs = [int(v) for v in ip["foreground_crop"]["crop_shape"]]
        in_crop = np.zeros(img.shape[1:], dtype=np.bool_)
        in_crop[pb[0] : pb[0] + cs[0], pb[1] : pb[1] + cs[1], pb[2] : pb[2] + cs[2]] = True
        zero4_in_crop = zero4_pp & in_crop

        # Channel stats in preprocessed space
        pp_channel_stats: Dict[str, Dict[str, float]] = {}
        for ci, mname in enumerate(MODALITY_ORDER_V2):
            ch = img[ci]
            pp_channel_stats[mname] = {
                "fg_mean": round(float(ch[fg_pp].mean()), 5),
                "fg_std": round(float(ch[fg_pp].std()), 5),
                "fg_p01": round(float(np.percentile(ch[fg_pp], 1)), 4),
                "fg_p50": round(float(np.percentile(ch[fg_pp], 50)), 4),
                "fg_p99": round(float(np.percentile(ch[fg_pp], 99)), 4),
                "all_four_zero_max_abs": float(np.abs(ch[zero4_pp]).max()) if np.any(zero4_pp) else 0.0,
            }

        # Individual window forward passes BEFORE blending
        sx_l = compute_window_starts_1d(img.shape[1], roi[0], sw_config.overlap)
        sy_l = compute_window_starts_1d(img.shape[2], roi[1], sw_config.overlap)
        sz_l = compute_window_starts_1d(img.shape[3], roi[2], sw_config.overlap)
        windows = [(sx, sy, sz) for sx in sx_l for sy in sy_l for sz in sz_l]

        acc_logits = torch.zeros((1, NUM_CLASSES_V2, *img.shape[1:]), dtype=torch.float32, device=device)
        acc_weights = torch.zeros((1, 1, *img.shape[1:]), dtype=torch.float32, device=device)
        any_raw_win_z4_fg = np.zeros(img.shape[1:], dtype=np.bool_)
        raw_window_outputs: List[Dict[str, Any]] = []
        raw_win_logits_cache: List[Tuple[Tuple[int, int, int], np.ndarray]] = []

        with torch.no_grad():
            for wi, (sx, sy, sz) in enumerate(windows):
                sl = (slice(sx, sx + roi[0]), slice(sy, sy + roi[1]), slice(sz, sz + roi[2]))
                patch = torch.from_numpy(img[(slice(None),) + sl]).unsqueeze(0).to(device)
                with torch.amp.autocast("cuda", enabled=use_amp_eff):
                    w_out = model(patch)
                w_out_f = w_out.float()
                w_finite = bool(torch.isfinite(w_out_f).all().item())
                w_np = w_out_f[0].cpu().numpy()  # (5, rD, rH, rW)
                w_pred = w_np.argmax(axis=0).astype(LABEL_DTYPE_V2)

                w_z4_all = zero4_pp[sl]
                w_z4_crop = zero4_in_crop[sl]
                w_z4_crop_fg = w_z4_crop & (w_pred > 0)
                by_cls = {
                    CLASS_CODES_V2[c]: int(np.count_nonzero(w_z4_crop_fg & (w_pred == c)))
                    for c in range(1, NUM_CLASSES_V2)
                }
                raw_window_outputs.append(
                    {
                        "window_index": wi,
                        "start_xyz": [int(sx), int(sy), int(sz)],
                        "fg_fraction": round(float(fg_pp[sl].mean()), 4),
                        "all_logits_finite": w_finite,
                        "zero4_pred_all": int(np.count_nonzero(w_z4_all & (w_pred > 0))),
                        "zero4_pred_in_crop": int(np.count_nonzero(w_z4_crop_fg)),
                        "zero4_pred_in_crop_by_class": by_cls,
                        "total_window_pred_fg": int(np.count_nonzero(w_pred > 0)),
                    }
                )
                raw_win_logits_cache.append(((sx, sy, sz), w_np))
                acc_logits[:, :, sx : sx + roi[0], sy : sy + roi[1], sz : sz + roi[2]] += w_out_f * blend_w
                acc_weights[:, :, sx : sx + roi[0], sy : sy + roi[1], sz : sz + roi[2]] += blend_w
                any_raw_win_z4_fg[sl] |= w_z4_crop_fg

        blended_logits = (acc_logits / acc_weights)[0].cpu().numpy()  # (5, D, H, W)
        blended_pred = blended_logits.argmax(axis=0).astype(LABEL_DTYPE_V2)
        post_z4_crop_fg = zero4_in_crop & (blended_pred > 0)
        n_post_z4 = int(np.count_nonzero(post_z4_crop_fg))
        n_already_raw = int(np.count_nonzero(post_z4_crop_fg & any_raw_win_z4_fg))
        n_only_blend = int(np.count_nonzero(post_z4_crop_fg & (~any_raw_win_z4_fg)))

        # Native-space restoration check
        pred_nat_nii = restore_label_to_native_nifti(blended_pred[None], rec)
        pred_nat = np.asarray(pred_nat_nii.dataobj).astype(LABEL_DTYPE_V2)
        n_nat_fg = int(np.count_nonzero(pred_nat > 0))
        n_pp_crop_fg = int(np.count_nonzero(blended_pred[in_crop] > 0))

        # Post-hoc reference alignment ONLY to measure reference lesion voxels per window (NEVER used in inference)
        loaded_with_lbl = load_case_v2(cpaths, case_id=cid, include_label=True)
        pp_with_lbl = preprocess_loaded_case(loaded_with_lbl, include_label=True, config=preprocess_config)
        ref_pp = pp_with_lbl.label[0] if pp_with_lbl.label is not None else np.zeros(img.shape[1:], dtype=LABEL_DTYPE_V2)
        for w_entry in raw_window_outputs:
            sx, sy, sz = w_entry["start_xyz"]
            w_ref = ref_pp[sx : sx + roi[0], sy : sy + roi[1], sz : sz + roi[2]]
            w_entry["posthoc_ref_fg_voxels"] = int(np.count_nonzero(w_ref > 0))

        # Choose one deterministic traced all-four-zero coordinate inside the crop box
        # (if affected: highest-logit foreground all-four-zero voxel; if unaffected: median all-four-zero voxel inside crop)
        if n_post_z4 > 0:
            z4_pts = np.argwhere(post_z4_crop_fg)
            fg_max = blended_logits[1:, z4_pts[:, 0], z4_pts[:, 1], z4_pts[:, 2]].max(axis=0)
            best_i = int(np.argmax(fg_max))
            px, py, pz = [int(v) for v in z4_pts[best_i].tolist()]
            coord_role = "peak_all_four_zero_false_positive"
        else:
            z4_pts = np.argwhere(zero4_in_crop)
            mid_i = len(z4_pts) // 2
            px, py, pz = [int(v) for v in z4_pts[mid_i].tolist()]
            coord_role = "median_all_four_zero_in_crop_true_negative"

        # Map traced preprocessed coordinate back to native coordinate cleanly via restore_to_native on an indicator
        marker_pp = np.zeros(img.shape[1:], dtype=LABEL_DTYPE_V2)
        marker_pp[px, py, pz] = 1
        marker_nat = np.asarray(restore_label_to_native_nifti(marker_pp[None], rec).dataobj)
        nat_pts = np.argwhere(marker_nat == 1)
        nx, ny, nz = [int(v) for v in nat_pts[0].tolist()]
        raw_vals = {
            m: float(loaded.images[mi][nx, ny, nz]) for mi, m in enumerate(MODALITY_ORDER_V2)
        }
        pp_vals = {m: float(img[mi, px, py, pz]) for mi, m in enumerate(MODALITY_ORDER_V2)}

        per_win_at_coord = []
        for wi, ((sx, sy, sz), w_np) in enumerate(raw_win_logits_cache):
            if sx <= px < sx + roi[0] and sy <= py < sy + roi[1] and sz <= pz < sz + roi[2]:
                lv = w_np[:, px - sx, py - sy, pz - sz]
                per_win_at_coord.append(
                    {
                        "window_index": wi,
                        "start_xyz": [int(sx), int(sy), int(sz)],
                        "logits": {CLASS_CODES_V2[c]: round(float(lv[c]), 4) for c in range(NUM_CLASSES_V2)},
                        "pred_class": CLASS_CODES_V2[int(np.argmax(lv))],
                    }
                )
        bl_lv = blended_logits[:, px, py, pz]
        bl_exp = np.exp(bl_lv - bl_lv.max())
        bl_prob = bl_exp / bl_exp.sum()
        del raw_win_logits_cache

        # Exploratory BN batch-stat diagnostic (optional, dropout strictly OFF)
        exploratory_bn_res: Optional[Dict[str, Any]] = None
        if probe_model is not None:
            p_acc_l = torch.zeros((1, NUM_CLASSES_V2, *img.shape[1:]), dtype=torch.float32, device=device)
            p_acc_w = torch.zeros((1, 1, *img.shape[1:]), dtype=torch.float32, device=device)
            with torch.no_grad():
                for sx, sy, sz in windows:
                    patch = torch.from_numpy(
                        img[:, sx : sx + roi[0], sy : sy + roi[1], sz : sz + roi[2]]
                    ).unsqueeze(0).to(device)
                    with torch.amp.autocast("cuda", enabled=use_amp_eff):
                        po = probe_model(patch).float()
                    p_acc_l[:, :, sx : sx + roi[0], sy : sy + roi[1], sz : sz + roi[2]] += po * blend_w
                    p_acc_w[:, :, sx : sx + roi[0], sy : sy + roi[1], sz : sz + roi[2]] += blend_w
            p_pred = (p_acc_l / p_acc_w).argmax(dim=1)[0].cpu().numpy()
            p_z4_crop = int(np.count_nonzero(zero4_in_crop & (p_pred > 0)))
            exploratory_bn_res = {
                "disclaimer": (
                    "Exploratory inference-time diagnostic ONLY (BatchNorm3d evaluated with per-window "
                    "batch statistics, momentum=0.0, all Dropout layers strictly in eval() mode). "
                    "NOT a valid trained normalization ablation and NOT a deployable inference modification."
                ),
                "all_dropout_layers_eval": probe_dropouts_eval,
                "standard_eval_zero4_in_crop_pred": n_post_z4,
                "exploratory_bn_batchstat_zero4_in_crop_pred": p_z4_crop,
                "delta_zero4_in_crop_pred": p_z4_crop - n_post_z4,
                "exploratory_total_in_crop_pred": int(np.count_nonzero(in_crop & (p_pred > 0))),
            }

        traced_cases.append(
            {
                "case_id": cid,
                "preprocessing_stage": {
                    "crop_shape": cs,
                    "final_pp_shape": list(img.shape[1:]),
                    "pad_before": pb,
                    "pad_after": pa,
                    "channel_stats": pp_channel_stats,
                },
                "window_stage": {
                    "n_windows": len(windows),
                    "window_grid": [len(sx_l), len(sy_l), len(sz_l)],
                    "windows": raw_window_outputs,
                },
                "blending_stage": {
                    "post_blend_zero4_in_crop_pred": n_post_z4,
                    "already_fg_in_at_least_one_raw_window": n_already_raw,
                    "introduced_only_by_blend": n_only_blend,
                },
                "restoration_stage": {
                    "pp_in_crop_pred_fg_total": n_pp_crop_fg,
                    "native_pred_fg_total": n_nat_fg,
                    "exact_count_preserved": (n_nat_fg == n_pp_crop_fg),
                },
                "traced_coordinate": {
                    "role": coord_role,
                    "native_xyz": [nx, ny, nz],
                    "pp_xyz": [px, py, pz],
                    "raw_native_intensities": raw_vals,
                    "preprocessed_intensities": pp_vals,
                    "covering_raw_windows": per_win_at_coord,
                    "post_blend_logits": {
                        CLASS_CODES_V2[c]: round(float(bl_lv[c]), 4) for c in range(NUM_CLASSES_V2)
                    },
                    "post_blend_probs": {
                        CLASS_CODES_V2[c]: round(float(bl_prob[c]), 4) for c in range(NUM_CLASSES_V2)
                    },
                    "post_blend_pred_class": CLASS_CODES_V2[int(blended_pred[px, py, pz])],
                    "restored_native_pred_class": CLASS_CODES_V2[int(pred_nat[nx, ny, nz])],
                },
                "exploratory_bn_batchstat_probe": exploratory_bn_res,
            }
        )

    # Assert original model weights & BatchNorm buffers were NOT modified
    orig_buffers_unchanged = all(
        torch.equal(mod.running_mean.detach().cpu(), bn_snap[name][0])
        and torch.equal(mod.running_var.detach().cpu(), bn_snap[name][1])
        and torch.equal(mod.num_batches_tracked.detach().cpu(), bn_snap[name][2])
        for name, mod in model.named_modules()
        if isinstance(mod, nn.BatchNorm3d)
    )
    orig_params_unchanged = all(
        torch.equal(p.detach().cpu(), param_snap[name])
        for name, p in model.named_parameters()
    )
    if not (orig_buffers_unchanged and orig_params_unchanged):
        raise RuntimeError("Original model weights or BatchNorm buffers were unexpectedly mutated!")

    return {
        "diagnostic_version": PILOT_REVIEW_V2_VERSION,
        "original_weights_unchanged": orig_params_unchanged,
        "original_batchnorm_buffers_unchanged": orig_buffers_unchanged,
        "traced_cases": traced_cases,
    }


def plot_zero_background_diagnostic_v2(
    zero4_audit: Mapping[str, Any],
    bn_probe: Mapping[str, Any],
    trace_report: Mapping[str, Any],
    output_path: Path,
) -> str:
    """
    Render 3-panel Milestone 3B zero-background diagnostic figure:
      A. All-41 inner-validation scan ranking of foreground voxels predicted inside
         all-four-zero MRI regions (log scale).
      B. Per-window all-four-zero foreground counts BEFORE overlap blending on
         severely affected vs. unaffected traced cases (annotated by y-position
         and post-hoc reference lesion voxels).
      C. Pure-zero 128^3 eval() probe class breakdown + exploratory BN batch-stat
         diagnostic comparison (explicitly marked NOT a trained ablation).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(18.2, 5.8), dpi=170)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.79, bottom=0.17, wspace=0.30)

    # Panel A: Top 12 most affected scans + unaffected count callout
    ax = axes[0]
    scans = list(zero4_audit["per_scan"])
    top_n = scans[:12]
    labels_a = [r["case_id"].replace("BraTS-GLI-", "") for r in top_n]
    vals_a = [max(int(r["all_four_zero_pred_voxels"]), 0) for r in top_n]
    colors_a = ["#DC2626" if v >= 10_000 else ("#F59E0B" if v >= 1_000 else "#60A5FA") for v in vals_a]
    y_a = np.arange(len(top_n))
    bars = ax.barh(y_a, [max(v, 1) for v in vals_a], color=colors_a, edgecolor="#0F172A", linewidth=0.5, height=0.65)
    ax.set_xscale("log")
    ax.set_yticks(y_a)
    ax.set_yticklabels(labels_a, fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlim(1, max(max(vals_a) * 6, 100))
    for b, v in zip(bars, vals_a):
        ax.text(max(v, 1) * 1.15, b.get_y() + b.get_height() / 2, f"{v:,}", va="center", fontsize=7.4, fontweight="bold")
    ax.set_xlabel("Predicted Foreground Voxels in All-Four-Zero MRI (log)")
    ax.set_title(
        f"A. Top 12 Affected Inner-Val Scans\n({zero4_audit['n_scans_with_all_four_zero_pred']}/{zero4_audit['n_scans_total']} > 0; "
        f"{zero4_audit['n_scans_unaffected_zero_pred']} Unaffected = 0; 0 Outside Crop)",
        fontweight="bold",
        fontsize=9.2,
    )
    ax.grid(axis="x", alpha=0.35, ls="--")

    # Panel B: Per-window all-four-zero predictions BEFORE overlap blending
    ax = axes[1]
    traced = list(trace_report["traced_cases"])
    w_colors = ["#DC2626", "#F97316", "#2563EB", "#10B981"]
    x_w = np.arange(max((len(tc["window_stage"]["windows"]) for tc in traced), default=1))
    width = 0.8 / max(len(traced), 1)
    for ti, tc in enumerate(traced):
        wins = tc["window_stage"]["windows"]
        w_vals = [int(w["zero4_pred_in_crop"]) / 1e3 for w in wins]
        offset = (ti - (len(traced) - 1) / 2.0) * width
        short_id = tc["case_id"].replace("BraTS-GLI-", "")
        ax.bar(
            x_w[: len(wins)] + offset,
            w_vals,
            width=width,
            color=w_colors[ti % len(w_colors)],
            edgecolor="#0F172A",
            linewidth=0.5,
            label=f"{short_id} (only_blend={tc['blending_stage']['introduced_only_by_blend']})",
        )
    if traced:
        first_wins = traced[0]["window_stage"]["windows"]
        xt_lbls = [f"w{w['window_index']}\ny={w['start_xyz'][1]}" for w in first_wins]
        ax.set_xticks(x_w[: len(first_wins)])
        ax.set_xticklabels(xt_lbls, fontsize=7.6)
    max_b = max(
        (int(w["zero4_pred_in_crop"]) / 1e3 for tc in traced for w in tc["window_stage"]["windows"]),
        default=1.0,
    )
    ax.set_ylim(0, max(max_b * 1.32, 1.0))
    ax.set_ylabel("All-Four-Zero Pred Voxels in Crop (thousands)")
    ax.set_xlabel("Individual 128^3 Sliding Window (Before Blending)")
    ax.set_title(
        "B. Pre-Blend Per-Window Origins\n(100% Arise Inside Raw Posterior Windows; 0 From Blend)",
        fontweight="bold",
        fontsize=9.2,
    )
    ax.grid(axis="y", alpha=0.35, ls="--")
    ax.legend(fontsize=7.2, loc="upper center", ncol=2, frameon=True)

    # Panel C: Pure-zero 128^3 eval() probe + exploratory BN diagnostic
    ax = axes[2]
    probe_key = "amp" if "amp" in bn_probe["pure_zero_input_probes"] else "fp32"
    zp = bn_probe["pure_zero_input_probes"][probe_key]
    z_counts = zp["predicted_counts_by_class"]
    fg_classes = ["NETC", "SNFH", "ET", "RC"]
    fg_cols = ["#00E5FF", "#FFD700", "#FF3B30", "#A855F7"]
    fg_vals = [int(z_counts[c]) / 1e3 for c in fg_classes]
    bars_c = ax.bar(fg_classes, fg_vals, color=fg_cols, edgecolor="#0F172A", linewidth=0.7)
    for b, v in zip(bars_c, fg_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + max(fg_vals) * 0.03, f"{v:.1f}k", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_ylim(0, max(max(fg_vals) * 1.28, 1.0))
    ax.set_ylabel("Predicted Voxels on Pure-Zero 128^3 Input (thousands)")
    ax.set_xlabel("Predicted Foreground Class (Standard eval() Mode)")
    ax.set_title(
        f"C. Pure-Zero 128^3 Input Probe ({probe_key.upper()})\n"
        f"({zp['predicted_fg_voxels']:,} FG Vox = {zp['predicted_fg_fraction']*100:.1f}% of Cube)",
        fontweight="bold",
        fontsize=9.2,
    )
    ax.grid(axis="y", alpha=0.35, ls="--")

    # Add concise exploratory BN summary inset box (clearly labeled exploratory)
    bn_lines = ["Exploratory BN Batch-Stat Probe", "(Dropout OFF; NOT Trained Ablation):"]
    for tc in traced:
        ep = tc.get("exploratory_bn_batchstat_probe")
        if ep is not None:
            sid = tc["case_id"].replace("BraTS-GLI-", "")
            bn_lines.append(
                f"  {sid}: {ep['standard_eval_zero4_in_crop_pred']:,} -> {ep['exploratory_bn_batchstat_zero4_in_crop_pred']:,}"
            )
    ax.text(
        0.97,
        0.96,
        "\n".join(bn_lines),
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.1,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8FAFC", "edgecolor": "#475569", "alpha": 0.94},
    )

    fig.suptitle(
        "Milestone 3B Extension — All-Four-Zero MRI False-Prediction Trace & BatchNorm Diagnostic (Read-Only on best.pt)",
        fontsize=11.6,
        fontweight="bold",
        y=0.96,
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=170)
    plt.close(fig)
    return str(output_path)


__all__ = [
    "EXPECTED_TRAINING_SOURCE_COMMIT",
    "MODALITY_DISPLAY_NAMES_V2",
    "PILOT_REVIEW_V2_VERSION",
    "analyze_pilot_weaknesses_v2",
    "audit_all_four_zero_predictions_v2",
    "compare_reproduced_vs_saved_v2",
    "inspect_checkpoint_batchnorm_and_zero_probe_v2",
    "plot_all_vs_present_dice_v2",
    "plot_failure_diagnostics_v2",
    "plot_patient_level_review_v2",
    "plot_review_learning_curves_v2",
    "plot_review_triplanar_overlay_v2",
    "plot_zero_background_diagnostic_v2",
    "reproduce_inner_validation_review_v2",
    "select_review_overlay_cases_v2",
    "trace_zero_background_pipeline_v2",
    "verify_original_artifacts_unmodified_v2",
    "verify_recovered_pilot_artifacts_v2",
]
