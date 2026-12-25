"""
CranioVision — Corrected 5-Class 3D Grad-CAM Engine for Frozen Scratch SwinUNETR (v2).

Strictly isolated from legacy 4-class ``transforms.py``, ``grad_cam.py``,
``predict.py``, ``config.py``, ``backend/``, ``frontend/``, and nnU-Net files.

Architectural & Mathematical Design
-----------------------------------
1. Strict v2 reuse:
   - Model factory: ``build_swin_unetr_v2(SWIN_UNETR_PRESETS_V2["swin_unetr_f48"], strict_monai_pin=True)``
     (pinned ``monai==1.5.2``, ``62,192,039`` parameters, non-affine ``InstanceNorm3d``
     in CNN decoder blocks + ``LayerNorm`` in SwinViT encoder).
   - Checkpoint loading: ``load_checkpoint_v2`` with verified ``manifest_structure_sha256``
     and verified checkpoint file SHA-256 (``SWIN_EXPECTED_CHECKPOINT_SHA256``).
   - Preprocessing: strictly image-only ``preprocessing_v2.preprocess_loaded_case(..., include_label=False)``.
     Reference segmentation masks are NEVER loaded.
   - Core Grad-CAM & restoration: reuses ``gradcam_v2.py`` directly
     (``compute_gradcam_for_preprocessed_volume_v2``, ``restore_float_volume_to_native_v2``,
     ``dry_run_target_layers_v2``, ``validate_target_class_v2``, ``resolve_target_layer_v2``).
2. Explicit named target layer (empirically verified via C1 dry run):
   - Pre-InstanceNorm ``decoder1.conv_block.conv2`` and ``decoder2.conv_block.conv2``
     immediately precede MONAI's ``InstanceNorm3d(affine=False, track_running_stats=False)``
     (``norm2``), causing exact zero-mean gradient cancellation
     (``sum_{x,y,z} d S_c / d A_k == 0`` -> ``|GAP(grad)| / |grad| = 1.12e-5 to 1.17e-3``).
   - Deeper post-IN decoder blocks ``decoder2`` (``64^3``, 48ch) and ``decoder3``
     (``32^3``, 96ch) suffer heavy downstream InstanceNorm attenuation and spatial
     localization collapse across focal compartments (e.g., ``decoder2`` ET ``SBR=0.39``,
     SNFH ``SBR=0.91``; ``decoder3`` ET/RC ``SBR=0.00``).
   - Selected default target layer is therefore ``decoder1`` (``UnetrUpBlock``,
     full-resolution ``128^3``, 48 channels, numerically identical output to
     ``decoder1.conv_block`` after ``InstanceNorm3d + residual + LeakyReLU``), which
     feeds directly into the ``1x1x1`` classification head ``out.conv.conv`` (``48 -> 5``).
     It yields finite, non-collapsed, strongly localized maps across all 4 foreground
     classes (dry-run SBR ``126.3–1346.4``, Conc ``0.650–0.978``).
3. Saved-prediction alignment & strict absent-target fast path:
   - ``align_native_prediction_to_preprocessed_v2`` maps SwinUNETR's OWN saved native
     prediction onto the exact ``preprocessing_v2`` grid using the recorded image-only
     orientation, optional nearest-neighbor spacing, foreground crop, and symmetric pad.
   - When ``|Omega_c| == 0``, immediately returns ``status="target_absent"`` with an
     all-zero native heatmap (0 model forward passes, never fabricating attribution).
"""
from __future__ import annotations

import copy
import gc
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
from nibabel.orientations import apply_orientation

from ..data.labels_v2 import CLASS_CODES_V2, NUM_CLASSES_V2, validate_raw_labels
from ..data.patient_splits import DEFAULT_MANIFEST_PATH
from ..data.preprocessing_v2 import (
    DEFAULT_PREPROCESS_CONFIG_V2,
    LABEL_DTYPE_V2,
    PreprocessConfigV2,
    _resample_axis_aligned,
    load_case_v2,
    load_verified_manifest_v2,
    preprocess_loaded_case,
)
from ..training.checkpoints_v2 import load_checkpoint_v2
from ..training.swin_unetr_fold0_v2 import (
    SWIN_UNETR_PRESETS_V2,
    build_swin_unetr_v2,
)
from .gradcam_v2 import (
    GradCAMConfigV2,
    compute_gradcam_for_preprocessed_volume_v2,
    compute_sha256_file_v2,
    dry_run_target_layers_v2,
    resolve_target_layer_v2,
    restore_float_volume_to_native_v2,
    validate_target_class_v2,
)
from .sliding_window_v2 import SlidingWindowConfigV2

GRADCAM_SWIN_V2_VERSION = "cranovision_gradcam_swin_v2.0.0"

SWIN_EXPECTED_CHECKPOINT_SHA256 = (
    "f9f694f131babd529e9e8d2feec1c73ace9a7b31797fb4fa2440de16fac72692"
)

# Verified scratch SwinUNETR (swin_unetr_f48, monai==1.5.2) decoder module paths
DEFAULT_SWIN_TARGET_LAYER_V2 = "decoder1"
SWIN_DECODER1_CONV_BLOCK_V2 = "decoder1.conv_block"
SWIN_DECODER1_PRE_IN_LAYER_V2 = "decoder1.conv_block.conv2"
SWIN_DECODER2_LAYER_V2 = "decoder2"
SWIN_DECODER2_CONV_BLOCK_V2 = "decoder2.conv_block"
SWIN_DECODER2_PRE_IN_LAYER_V2 = "decoder2.conv_block.conv2"
SWIN_DECODER3_LAYER_V2 = "decoder3"
SWIN_DECODER3_CONV_BLOCK_V2 = "decoder3.conv_block"

SWIN_DRY_RUN_CANDIDATE_LAYERS_V2: Tuple[str, ...] = (
    DEFAULT_SWIN_TARGET_LAYER_V2,
    SWIN_DECODER1_CONV_BLOCK_V2,
    SWIN_DECODER1_PRE_IN_LAYER_V2,
    SWIN_DECODER2_LAYER_V2,
    SWIN_DECODER2_CONV_BLOCK_V2,
    SWIN_DECODER2_PRE_IN_LAYER_V2,
    SWIN_DECODER3_LAYER_V2,
    SWIN_DECODER3_CONV_BLOCK_V2,
)

SWIN_TARGET_LAYER_SELECTION_RATIONALE_V2 = (
    "Pre-InstanceNorm decoder1.conv_block.conv2 and decoder2.conv_block.conv2 immediately "
    "precede MONAI non-affine InstanceNorm3d (norm2), suffering exact zero-mean gradient "
    "cancellation (sum dS_c/dA_k == 0 -> |GAP(grad)|/|grad| = 1.12e-5 to 1.17e-3, collapsed=True). "
    "Deeper post-IN stages decoder2 (64^3, 48ch) and decoder3 (32^3, 96ch) suffer downstream "
    "InstanceNorm attenuation and fail localization on focal compartments (decoder2 ET SBR=0.39, "
    "SNFH SBR=0.91; decoder3 ET/RC SBR=0.00). Post-IN decoder1 (128^3, 48ch, identical output to "
    "decoder1.conv_block feeding out.conv.conv 48->5) is non-collapsed (|GAP|/|grad| = 1.99-2.28) "
    "and strongly localized across all 4 foreground classes (ET SBR=1346.4, NETC SBR=626.3, "
    "RC SBR=418.4, SNFH SBR=126.3)."
)


def default_swin_gradcam_config_v2(
    *,
    target_layer_name: str = DEFAULT_SWIN_TARGET_LAYER_V2,
    roi_size: Tuple[int, int, int] = (128, 128, 128),
    overlap: float = 0.5,
    blend_mode: str = "gaussian",
    sigma_scale: float = 0.125,
    min_raw_max: float = 1e-8,
    use_downstream_only_grad: bool = True,
) -> GradCAMConfigV2:
    """Build a ``GradCAMConfigV2`` matching the frozen scratch SwinUNETR inference geometry."""
    return GradCAMConfigV2(
        target_layer_name=str(target_layer_name),
        sw_config=SlidingWindowConfigV2(
            roi_size=tuple(int(s) for s in roi_size),
            overlap=float(overlap),
            blend_mode=str(blend_mode),
            sigma_scale=float(sigma_scale),
            sw_batch_size=1,
            use_amp=False,
        ),
        min_raw_max=float(min_raw_max),
        use_downstream_only_grad=bool(use_downstream_only_grad),
    )


def load_frozen_swin_unetr_v2(
    checkpoint_path: Path,
    *,
    preset_name: str = "swin_unetr_f48",
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    expected_checkpoint_sha256: Optional[str] = SWIN_EXPECTED_CHECKPOINT_SHA256,
    strict_monai_pin: bool = True,
    device: torch.device = torch.device("cpu"),
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Build the frozen 5-class scratch SwinUNETR (``swin_unetr_f48``, pinned ``monai==1.5.2``),
    verify checkpoint SHA-256 and manifest SHA-256, load weights via ``load_checkpoint_v2``,
    and return ``(model.eval(), provenance_dict)``.
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"SwinUNETR checkpoint file not found: {checkpoint_path}")

    actual_ckpt_sha = compute_sha256_file_v2(checkpoint_path)
    if expected_checkpoint_sha256 is not None and actual_ckpt_sha != expected_checkpoint_sha256:
        raise ValueError(
            f"SwinUNETR checkpoint SHA-256 mismatch for {checkpoint_path}: "
            f"actual={actual_ckpt_sha} != expected={expected_checkpoint_sha256}."
        )

    manifest = load_verified_manifest_v2(manifest_path)
    manifest_sha = str(manifest["manifest_structure_sha256"])

    if preset_name not in SWIN_UNETR_PRESETS_V2:
        raise ValueError(
            f"Unknown SwinUNETR preset {preset_name!r}; expected one of {sorted(SWIN_UNETR_PRESETS_V2)}."
        )

    model, model_meta = build_swin_unetr_v2(
        SWIN_UNETR_PRESETS_V2[preset_name],
        strict_monai_pin=strict_monai_pin,
    )
    model = model.to(device)
    ckpt = load_checkpoint_v2(
        checkpoint_path,
        model=model,
        restore_rng=False,
        map_location=device,
        expected_manifest_sha256=manifest_sha,
    )
    model.eval()

    provenance: Dict[str, Any] = {
        "gradcam_swin_v2_version": GRADCAM_SWIN_V2_VERSION,
        "architecture_family": model_meta["architecture_family"],
        "monai_class": model_meta["monai_class"],
        "monai_info": model_meta["monai_info"],
        "model_preset": preset_name,
        "parameter_counts": model_meta["parameter_counts"],
        "normalization_summary": model_meta["normalization_summary"],
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": actual_ckpt_sha,
        "checkpoint_sha256_verified": bool(
            expected_checkpoint_sha256 is None or actual_ckpt_sha == expected_checkpoint_sha256
        ),
        "manifest_id": str(manifest["manifest_id"]),
        "manifest_structure_sha256": manifest_sha,
        "epoch": int(ckpt.get("epoch", -1)),
        "step": int(ckpt.get("step", -1)),
        "device": str(device),
    }
    return model, provenance


def run_swin_target_layer_dry_run_v2(
    model: nn.Module,
    *,
    candidate_layers: Sequence[str] = SWIN_DRY_RUN_CANDIDATE_LAYERS_V2,
    patch_size: Tuple[int, int, int] = (128, 128, 128),
    target_class: int = 2,
    input_patch: Optional[torch.Tensor] = None,
    support_mask: Optional[torch.Tensor] = None,
    device: Optional[torch.device] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run ``gradcam_v2.dry_run_target_layers_v2`` across SwinUNETR decoder candidates."""
    report = dry_run_target_layers_v2(
        model,
        candidate_layers=candidate_layers,
        patch_size=patch_size,
        target_class=target_class,
        input_patch=input_patch,
        support_mask=support_mask,
        device=device,
        seed=seed,
    )
    report["gradcam_swin_v2_version"] = GRADCAM_SWIN_V2_VERSION
    return report


def resolve_saved_swin_prediction_path_v2(saved_predictions_dir: Path, case_id: str) -> Path:
    """Resolve SwinUNETR's saved native prediction NIfTI path for ``case_id``."""
    base = Path(saved_predictions_dir)
    for fname in (
        f"{case_id}_pred.nii.gz",
        f"{case_id}_pred_native.nii.gz",
        f"{case_id}.nii.gz",
        f"{case_id}_pred.nii",
    ):
        cand = base / fname
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"[{case_id}] Saved SwinUNETR native prediction not found in {base} "
        f"(checked {case_id}_pred.nii.gz, {case_id}_pred_native.nii.gz, {case_id}.nii.gz)."
    )


def load_saved_swin_prediction_nifti_v2(
    saved_predictions_dir: Path,
    case_id: str,
) -> Tuple[np.ndarray, np.ndarray, Path]:
    """Load SwinUNETR's saved native 5-class prediction NIfTI and validate raw labels."""
    pred_path = resolve_saved_swin_prediction_path_v2(saved_predictions_dir, case_id)
    nii = nib.load(str(pred_path))
    raw = np.asarray(nii.dataobj)
    if np.issubdtype(raw.dtype, np.floating):
        raw = np.rint(raw)
    validate_raw_labels(raw, context=f"{case_id}:saved_swin_pred")
    pred_u8 = np.ascontiguousarray(raw.astype(LABEL_DTYPE_V2, copy=False))
    affine = np.asarray(nii.affine, dtype=np.float64)
    return pred_u8, affine, pred_path


def align_native_prediction_to_preprocessed_v2(
    pred_native: np.ndarray,
    record: Mapping[str, Any],
    *,
    pred_affine: Optional[np.ndarray] = None,
    case_id: str = "",
    affine_tolerance: float = DEFAULT_PREPROCESS_CONFIG_V2.affine_tolerance,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Map a saved native-space 5-class prediction mask onto the exact ``preprocessing_v2``
    spatial grid using the image-only preprocessing record (orientation -> optional
    nearest-neighbor resample -> foreground crop -> symmetric pad).

    Never alters image preprocessing and never loads reference ground-truth masks.
    """
    ip = record["image_pipeline"]
    native_shape = tuple(int(s) for s in ip["native"]["shape"])
    native_affine = np.asarray(ip["native"]["affine"], dtype=np.float64)

    arr = np.asarray(pred_native)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if tuple(arr.shape) != native_shape:
        raise ValueError(
            f"[{case_id}] Saved native prediction shape {tuple(arr.shape)} != "
            f"native MRI shape {native_shape}."
        )
    aff_diff: Optional[float] = None
    if pred_affine is not None:
        aff_diff = float(np.max(np.abs(np.asarray(pred_affine, dtype=np.float64) - native_affine)))
        if aff_diff > float(affine_tolerance):
            raise ValueError(
                f"[{case_id}] Saved native prediction affine differs from native MRI affine "
                f"(max diff {aff_diff:.3e} > {affine_tolerance:.3e})."
            )

    if np.issubdtype(arr.dtype, np.floating):
        arr = np.rint(arr)
    validate_raw_labels(arr, context=f"{case_id}:align_native_pred")
    pred_u8 = arr.astype(LABEL_DTYPE_V2, copy=False)

    counts_native = {
        CLASS_CODES_V2[c]: int(np.count_nonzero(pred_u8 == c)) for c in range(NUM_CLASSES_V2)
    }

    # 1. Reorient to target orientation (axis flips/permutations only)
    xform = np.asarray(ip["orientation"]["ornt_transform"])
    pred_ras = np.ascontiguousarray(apply_orientation(pred_u8, xform)).astype(LABEL_DTYPE_V2)

    # 2. Optional nearest-neighbor resampling if image was resampled
    sp = ip["spacing"]
    if bool(sp["resampled"]):
        scale = sp["scale_input_per_output_voxel"]
        rs_shape = tuple(int(v) for v in sp["resampled_shape"])
        pred_rs = _resample_axis_aligned(pred_ras, scale, rs_shape, order=0).astype(LABEL_DTYPE_V2)
    else:
        pred_rs = pred_ras

    # 3. Foreground crop matching image bbox
    fc = ip["foreground_crop"]
    starts = [int(v) for v in fc["bbox_start"]]
    ends = [int(v) for v in fc["bbox_end_exclusive"]]
    pred_crop = pred_rs[starts[0]:ends[0], starts[1]:ends[1], starts[2]:ends[2]]

    # 4. Symmetric zero padding matching image pad
    pad_info = ip["padding"]
    pb = [int(v) for v in pad_info["pad_before"]]
    pa = [int(v) for v in pad_info["pad_after"]]
    pred_pp = np.pad(
        pred_crop,
        [(pb[0], pa[0]), (pb[1], pa[1]), (pb[2], pa[2])],
        mode="constant",
        constant_values=0,
    ).astype(LABEL_DTYPE_V2)

    expected_pp_shape = tuple(int(v) for v in pad_info["final_shape"])
    if tuple(pred_pp.shape) != expected_pp_shape:
        raise RuntimeError(
            f"[{case_id}] Aligned prediction shape {tuple(pred_pp.shape)} != "
            f"preprocessed shape {expected_pp_shape}."
        )

    counts_pp = {
        CLASS_CODES_V2[c]: int(np.count_nonzero(pred_pp == c)) for c in range(NUM_CLASSES_V2)
    }
    fg_voxels_lost = {
        CLASS_CODES_V2[c]: int(counts_native[CLASS_CODES_V2[c]] - counts_pp[CLASS_CODES_V2[c]])
        for c in range(1, NUM_CLASSES_V2)
    }

    alignment_info = {
        "native_shape": list(native_shape),
        "preprocessed_shape": list(expected_pp_shape),
        "affine_max_diff": aff_diff,
        "resampled": bool(sp["resampled"]),
        "counts_native": counts_native,
        "counts_preprocessed": counts_pp,
        "foreground_voxels_outside_image_crop": fg_voxels_lost,
    }
    return pred_pp, alignment_info


def compute_swin_gradcam_from_saved_prediction_v2(
    model: nn.Module,
    case_paths: Mapping[str, Optional[Path]],
    *,
    case_id: str,
    target_class: int,
    saved_prediction_path: Optional[Path] = None,
    pred_labels_native: Optional[np.ndarray] = None,
    pred_affine: Optional[np.ndarray] = None,
    config: Optional[GradCAMConfigV2] = None,
    preprocess_config: PreprocessConfigV2 = DEFAULT_PREPROCESS_CONFIG_V2,
    fixed_target_support_pp: Optional[Any] = None,
    device: Optional[torch.device] = None,
    save_native_nifti_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    End-to-end image-only 5-class Grad-CAM for frozen scratch SwinUNETR reusing
    SwinUNETR's OWN saved native prediction as fixed target support ``Omega_c``.

    Guarantees:
      1. Strictly image-only MRI loading & preprocessing (``include_label=False``;
         reference segmentation files are NEVER opened or consulted).
      2. Aligns SwinUNETR's saved native prediction onto the exact ``preprocessing_v2``
         grid without mutating image normalization or cropping.
      3. Fast-paths ``status="target_absent"`` with an all-zero native heatmap when
         ``|Omega_c| == 0`` (0 model forward passes).
      4. Reuses ``gradcam_v2.compute_gradcam_for_preprocessed_volume_v2`` and
         ``gradcam_v2.restore_float_volume_to_native_v2`` verbatim.
    """
    cls_int = validate_target_class_v2(target_class)
    gc_cfg = config if config is not None else default_swin_gradcam_config_v2()
    # Fail fast on invalid target layer name even on absent targets
    resolve_target_layer_v2(model, gc_cfg.target_layer_name)

    if pred_labels_native is None and fixed_target_support_pp is None:
        if saved_prediction_path is None:
            raise ValueError(
                "Provide saved_prediction_path, pred_labels_native, or fixed_target_support_pp."
            )
        p_nii = nib.load(str(saved_prediction_path))
        raw_p = np.asarray(p_nii.dataobj)
        if np.issubdtype(raw_p.dtype, np.floating):
            raw_p = np.rint(raw_p)
        validate_raw_labels(raw_p, context=f"{case_id}:saved_swin_pred")
        pred_labels_native = np.ascontiguousarray(raw_p.astype(LABEL_DTYPE_V2, copy=False))
        pred_affine = np.asarray(p_nii.affine, dtype=np.float64)

    # Strictly image-only loading & preprocessing (seg NEVER loaded)
    loaded = load_case_v2(
        case_paths,
        case_id=case_id,
        include_label=False,
        modality_order=preprocess_config.modality_order,
    )
    assert loaded.label is None, "Image-only SwinUNETR Grad-CAM must never load reference labels."
    brain_mask_native = (
        (loaded.images[0] != 0)
        | (loaded.images[1] != 0)
        | (loaded.images[2] != 0)
        | (loaded.images[3] != 0)
    )
    ref_header = copy.deepcopy(loaded.reference_header)
    pp_res = preprocess_loaded_case(loaded, include_label=False, config=preprocess_config)
    assert pp_res.label is None and pp_res.record["label_supplied"] is False
    del loaded
    gc.collect()

    pred_labels_pp: Optional[np.ndarray] = None
    alignment_info: Optional[Dict[str, Any]] = None
    if pred_labels_native is not None:
        pred_labels_pp, alignment_info = align_native_prediction_to_preprocessed_v2(
            pred_labels_native,
            pp_res.record,
            pred_affine=pred_affine,
            case_id=case_id,
            affine_tolerance=preprocess_config.affine_tolerance,
        )

    gc_res = compute_gradcam_for_preprocessed_volume_v2(
        model,
        pp_res.image,
        pp_res.foreground_mask,
        target_class=cls_int,
        config=gc_cfg,
        pred_labels_pp=pred_labels_pp,
        fixed_target_support_pp=fixed_target_support_pp,
        device=device,
    )

    rest_res = restore_float_volume_to_native_v2(
        gc_res["heatmap_pp"],
        pp_res.record,
        reference_header=ref_header,
        clip_range=(0.0, 1.0),
        brain_mask_native=brain_mask_native,
        save_nifti_path=save_native_nifti_path,
    )

    return {
        "gradcam_swin_v2_version": GRADCAM_SWIN_V2_VERSION,
        "case_id": case_id,
        "image_only_inference": True,
        "saved_prediction_path": None if saved_prediction_path is None else str(saved_prediction_path),
        "prediction_alignment": alignment_info,
        "status": gc_res["status"],
        "status_reason": gc_res["status_reason"],
        "target_class": gc_res["target_class"],
        "target_class_code": gc_res["target_class_code"],
        "target_class_name": gc_res["target_class_name"],
        "target_layer_name": gc_res["target_layer_name"],
        "support_source": gc_res["support_source"],
        "n_support_voxels": gc_res["n_support_voxels"],
        "n_total_windows": gc_res["n_total_windows"],
        "n_active_windows": gc_res["n_active_windows"],
        "active_windows": gc_res["active_windows"],
        "raw_max": gc_res["raw_max"],
        "all_finite": bool(gc_res["all_finite"] and rest_res["geometry_verified"]["all_finite"]),
        "activation_shape": gc_res["activation_shape"],
        "gradient_shape": gc_res["gradient_shape"],
        "gradcam_only_runtime_seconds": gc_res["gradcam_only_runtime_seconds"],
        "prediction_runtime_seconds": gc_res["prediction_runtime_seconds"],
        "total_runtime_seconds": gc_res["total_runtime_seconds"],
        "device": gc_res["device"],
        "preprocess_record": pp_res.record,
        "preprocessed_image": pp_res.image,
        "preprocessed_foreground_mask": pp_res.foreground_mask,
        "brain_mask_native": brain_mask_native,
        "pred_labels_pp": gc_res["pred_labels_pp"],
        "target_support_pp": gc_res["target_support_pp"],
        "active_window_mask_pp": gc_res["active_window_mask_pp"],
        "heatmap_pp": gc_res["heatmap_pp"],
        "heatmap_native": rest_res["heatmap_native"],
        "native_nifti": rest_res["nifti"],
        "saved_native_nifti_path": rest_res["saved_nifti_path"],
        "native_geometry_verified": rest_res["geometry_verified"],
    }


__all__ = [
    "DEFAULT_SWIN_TARGET_LAYER_V2",
    "GRADCAM_SWIN_V2_VERSION",
    "SWIN_DECODER1_CONV_BLOCK_V2",
    "SWIN_DECODER1_PRE_IN_LAYER_V2",
    "SWIN_DECODER2_CONV_BLOCK_V2",
    "SWIN_DECODER2_LAYER_V2",
    "SWIN_DECODER2_PRE_IN_LAYER_V2",
    "SWIN_DECODER3_CONV_BLOCK_V2",
    "SWIN_DECODER3_LAYER_V2",
    "SWIN_DRY_RUN_CANDIDATE_LAYERS_V2",
    "SWIN_EXPECTED_CHECKPOINT_SHA256",
    "SWIN_TARGET_LAYER_SELECTION_RATIONALE_V2",
    "GradCAMConfigV2",
    "align_native_prediction_to_preprocessed_v2",
    "compute_gradcam_for_preprocessed_volume_v2",
    "compute_swin_gradcam_from_saved_prediction_v2",
    "default_swin_gradcam_config_v2",
    "dry_run_target_layers_v2",
    "load_frozen_swin_unetr_v2",
    "load_saved_swin_prediction_nifti_v2",
    "resolve_saved_swin_prediction_path_v2",
    "resolve_target_layer_v2",
    "restore_float_volume_to_native_v2",
    "run_swin_target_layer_dry_run_v2",
    "validate_target_class_v2",
]
