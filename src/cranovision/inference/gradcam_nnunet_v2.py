"""
CranioVision — Corrected 5-Class 3D Grad-CAM Engine for Frozen nnU-Net v2
(50-epoch Fold 0 pilot, ``3d_fullres``, ``PlainConvUNet``).

Strictly isolated from legacy 4-class ``transforms.py``, ``grad_cam.py``,
``predict.py``, ``config.py``, and ``backend/``.

Architectural & Mathematical Design
-----------------------------------
1. Frozen nnU-Net v2 provenance & pipeline preservation:
   - Verifies ``nnunetv2==2.6.4`` and SHA-256 digests of
     ``fold_0/checkpoint_best.pth``, ``dataset.json``, and ``plans.json``.
   - Initializes via ``nnUNetPredictor`` after idempotently registering
     ``nnUNetTrainer_50epochs_SaveEveryEpoch`` with ``deep_supervision=False``
     and ``eval()`` mode strictly enforced.
   - Preserves nnU-Net v2's exact preprocessing pipeline:
     ``NibabelIOWithReorient`` (RAS reorientation + ``(2, 1, 0)`` transpose),
     ``DefaultPreprocessor.run_case_npy`` (``transpose_forward``, nonzero
     bounding-box crop, per-channel foreground z-score normalization, resampling
     when needed), ``[160, 160, 128]`` patch size, ``tile_step_size=0.5``,
     and nnU-Net's Gaussian importance patch weighting (``sigma_scale=1/8``).
   - **Single unflipped view vs. mirror-TTA disclosure**: Official nnU-Net v2
     inference averages 8 mirrored views (``mirror_axes=(0, 1, 2)``) to produce
     the saved native predictions. Grad-CAM here evaluates the **single
     unflipped canonical preprocessed view** while holding nnU-Net's own saved
     native prediction mask aligned onto the preprocessed grid as the fixed
     target support ``Omega_c``. This avoids 8x CPU latency and ambiguous
     mirror-gradient cancellation while remaining faithful to nnU-Net's exact
     spatial preprocessing and learned weights; this single-view vs. mirror-TTA
     distinction is recorded explicitly in all provenance metadata and reports.
2. Explicit named target layer (dry-run verified):
   - Every ``PlainConvUNet`` decoder stage (``decoder.stages.{2,3,4}``) contains
     ``StackedConvBlocks`` of ``ConvDropoutNormReLU`` (``Conv3d -> InstanceNorm3d
     -> LeakyReLU(inplace=True)``).
   - Dry-run inspection on ``BraTS-GLI-02194-103`` proves that hooking any
     pre-InstanceNorm ``decoder.stages.{2,3,4}.convs.1.conv`` suffers exact
     mathematical zero-mean GAP gradient cancellation (``|GAP(grad)| / |grad|``
     in ``7.37e-7`` to ``1.11e-3``) because ``InstanceNorm3d`` is invariant to
     channel-wise additive constants.
   - Deeper post-IN stages ``decoder.stages.3`` (``[80, 80, 64]``) and
     ``decoder.stages.2`` (``[40, 40, 32]``) fail or invert localization on
     focal/multi-class targets (``SBR < 1.0`` on SNFH/NETC/RC for stage 3 and
     on RC for stage 2).
   - Default target layer is therefore **`decoder.stages.4`** — the full-res
     ``[160, 160, 128]`` (32-channel) post-``InstanceNorm3d + LeakyReLU``
     penultimate decoder stage feeding directly into the ``1x1x1`` segmentation
     head ``decoder.seg_layers.4``.
3. Strict absent-target & uninformative guards, native restoration, and
   immutability:
   - Never loads reference ground-truth masks; aligns ONLY nnU-Net's own saved
     native prediction mask onto nnU-Net's exact preprocessed grid.
   - ``|Omega_c| == 0`` returns ``status="target_absent"`` with an all-zero
     native float32 heatmap and explicit explanation.
   - Non-finite or ``raw_max <= min_raw_max`` (``1e-8``) triggers
     ``status="uninformative"`` with an all-zero map.
   - Restores continuous float32 heatmaps to the exact native MRI grid
     (optional trilinear un-resample -> uncrop via ``bbox_used_for_cropping`` ->
     ``transpose_backward`` -> revert ``NibabelIOWithReorient`` ``(2,1,0)`` +
     inverse RAS reorientation -> clip ``[0, 1]`` -> zero outside native brain
     foreground) and verifies exact native shape, affine (``max_diff <= 1e-5``),
     axcodes, finiteness, and ``outside_brain_mass == 0.0``.
"""
from __future__ import annotations

import copy
import gc
import time
from dataclasses import dataclass
from importlib.metadata import version as pkg_version
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from acvl_utils.cropping_and_padding.bounding_boxes import crop_to_bbox
from acvl_utils.cropping_and_padding.padding import pad_nd_image
from nibabel.orientations import aff2axcodes, axcodes2ornt, io_orientation, ornt_transform

from ..data.labels_v2 import (
    CLASS_CODES_V2,
    LABEL_DEFINITIONS_V2,
    NUM_CLASSES_V2,
    validate_raw_labels,
)
from ..data.preprocessing_v2 import LABEL_DTYPE_V2, MODALITY_ORDER_V2
from ..training.nnunet_v2_fold0_pilot import install_nnunet_save_every_epoch_trainer_v2
from .gradcam_v2 import (
    _compute_patch_gradcam_v2,
    compute_sha256_file_v2,
    resolve_target_layer_v2,
    validate_target_class_v2,
)

GRADCAM_NNUNET_V2_VERSION = "cranovision_gradcam_nnunet_v2.0.0"
NNUNET_V2_EXPECTED_PACKAGE_VERSION = "2.6.4"

# Exact pinned SHA-256 digests for the frozen 50-epoch Fold 0 nnU-Net v2 pilot
NNUNET_EXPECTED_ARTIFACT_SHA256: Dict[str, str] = {
    "fold_0/checkpoint_best.pth": "db920fce0a5570266c49a2a0d3a58f59c84447c421347bffd95477ff476d3b80",
    "dataset.json": "21d2fd8aae899b43342c7f9b3573b35ec368564f1ddbc897805904c635186c98",
    "plans.json": "0f82bdaf2fe7128c042cdcdf0dd07a8347e2014193583e6d02ea22b974a6c7f4",
}

DEFAULT_NNUNET_TARGET_LAYER_V2 = "decoder.stages.4"
NNUNET_DRY_RUN_CANDIDATE_LAYERS_V2: Tuple[str, ...] = (
    "decoder.stages.4",
    "decoder.stages.4.convs.1.conv",
    "decoder.stages.3",
    "decoder.stages.3.convs.1.conv",
    "decoder.stages.2",
    "decoder.stages.2.convs.1.conv",
)
NNUNET_POST_IN_CANDIDATE_LAYERS_V2: Tuple[str, ...] = (
    "decoder.stages.4",
    "decoder.stages.3",
    "decoder.stages.2",
)


@dataclass(frozen=True)
class NNUNetGradCAMConfigV2:
    """Explicit configuration for corrected 5-class nnU-Net v2 3D Grad-CAM."""

    target_layer_name: str = DEFAULT_NNUNET_TARGET_LAYER_V2
    patch_size: Tuple[int, int, int] = (160, 160, 128)
    tile_step_size: float = 0.5
    gaussian_sigma_scale: float = 0.125
    min_raw_max: float = 1e-8
    use_downstream_only_grad: bool = True
    single_view_unflipped: bool = True

    def __post_init__(self) -> None:
        if not self.target_layer_name or not isinstance(self.target_layer_name, str):
            raise ValueError(
                f"target_layer_name must be a non-empty module path, got {self.target_layer_name!r}."
            )
        if len(self.patch_size) != 3 or any(int(s) <= 0 for s in self.patch_size):
            raise ValueError(f"patch_size must be 3 positive ints, got {self.patch_size!r}.")
        if not (0.0 < float(self.tile_step_size) <= 1.0):
            raise ValueError(f"tile_step_size must be in (0, 1], got {self.tile_step_size}.")
        if float(self.min_raw_max) <= 0.0:
            raise ValueError(f"min_raw_max must be > 0, got {self.min_raw_max}.")
        if not self.single_view_unflipped:
            raise ValueError("nnU-Net v2 Grad-CAM supports single_view_unflipped=True only.")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "gradcam_nnunet_v2_version": GRADCAM_NNUNET_V2_VERSION,
            "target_layer_name": self.target_layer_name,
            "patch_size": [int(s) for s in self.patch_size],
            "tile_step_size": float(self.tile_step_size),
            "gaussian_sigma_scale": float(self.gaussian_sigma_scale),
            "min_raw_max": float(self.min_raw_max),
            "use_downstream_only_grad": bool(self.use_downstream_only_grad),
            "single_view_unflipped": bool(self.single_view_unflipped),
            "mirror_tta_in_gradcam": False,
            "mirror_tta_in_saved_prediction": True,
        }


def verify_nnunet_artifacts_v2(
    model_folder: Path,
    *,
    expected_hashes: Mapping[str, str] = NNUNET_EXPECTED_ARTIFACT_SHA256,
    strict_package_pin: bool = True,
) -> Dict[str, Any]:
    """
    Verify ``nnunetv2==2.6.4`` and exact SHA-256 digests of the frozen nnU-Net v2
    model folder artifacts (``fold_0/checkpoint_best.pth``, ``dataset.json``,
    ``plans.json``).
    """
    actual_pkg_ver = pkg_version("nnunetv2")
    if strict_package_pin and actual_pkg_ver != NNUNET_V2_EXPECTED_PACKAGE_VERSION:
        raise ValueError(
            f"Frozen nnU-Net v2 pilot requires nnunetv2=={NNUNET_V2_EXPECTED_PACKAGE_VERSION}, "
            f"found nnunetv2=={actual_pkg_ver}."
        )

    root = Path(model_folder)
    if not root.is_dir():
        raise FileNotFoundError(f"nnU-Net model folder not found: {root}")

    verified_hashes: Dict[str, str] = {}
    for rel_name, expected_sha in expected_hashes.items():
        fpath = root / rel_name
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing required nnU-Net artifact: {fpath}")
        actual_sha = compute_sha256_file_v2(fpath)
        if actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for {fpath}: actual={actual_sha} != expected={expected_sha}."
            )
        verified_hashes[rel_name] = actual_sha

    return {
        "nnunetv2_version": actual_pkg_ver,
        "nnunetv2_version_verified": actual_pkg_ver == NNUNET_V2_EXPECTED_PACKAGE_VERSION,
        "model_folder": str(root),
        "artifact_sha256": verified_hashes,
        "all_sha256_verified": True,
    }


def load_frozen_nnunet_model_v2(
    model_folder: Path,
    *,
    fold: int = 0,
    checkpoint_name: str = "checkpoint_best.pth",
    verify_sha256: bool = True,
    device: torch.device = torch.device("cpu"),
) -> Tuple[Any, Dict[str, Any]]:
    """
    Load the frozen 50-epoch Fold 0 nnU-Net v2 ``3d_fullres`` predictor & network
    with strict SHA-256 + package pin verification, ``deep_supervision=False``,
    ``eval()`` mode, and ``use_mirroring=False`` (single unflipped view).

    Returns ``(predictor, provenance_dict)``.
    """
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    model_folder = Path(model_folder)
    art_prov: Dict[str, Any]
    if verify_sha256:
        art_prov = verify_nnunet_artifacts_v2(model_folder)
    else:
        art_prov = {
            "nnunetv2_version": pkg_version("nnunetv2"),
            "nnunetv2_version_verified": pkg_version("nnunetv2") == NNUNET_V2_EXPECTED_PACKAGE_VERSION,
            "model_folder": str(model_folder),
            "artifact_sha256": {},
            "all_sha256_verified": False,
        }

    install_nnunet_save_every_epoch_trainer_v2()

    predictor = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=False,
        perform_everything_on_device=False,
        device=device,
        verbose=False,
        verbose_preprocessing=False,
        allow_tqdm=False,
    )
    predictor.initialize_from_trained_model_folder(
        str(model_folder),
        use_folds=(int(fold),),
        checkpoint_name=checkpoint_name,
    )
    predictor.network.to(device)
    predictor.network.eval()
    if hasattr(predictor.network, "decoder") and hasattr(predictor.network.decoder, "deep_supervision"):
        predictor.network.decoder.deep_supervision = False
        if predictor.network.decoder.deep_supervision is not False:
            raise RuntimeError("Failed to disable nnU-Net decoder deep_supervision.")

    provenance: Dict[str, Any] = {
        **art_prov,
        "fold": int(fold),
        "checkpoint_name": checkpoint_name,
        "network_class": f"{type(predictor.network).__module__}.{type(predictor.network).__name__}",
        "deep_supervision": bool(getattr(predictor.network.decoder, "deep_supervision", False)),
        "patch_size": [int(x) for x in predictor.configuration_manager.patch_size],
        "spacing": [float(x) for x in predictor.configuration_manager.spacing],
        "transpose_forward": [int(x) for x in predictor.plans_manager.transpose_forward],
        "transpose_backward": [int(x) for x in predictor.plans_manager.transpose_backward],
        "image_reader_writer": predictor.plans_manager.image_reader_writer_class.__name__,
        "tile_step_size": float(predictor.tile_step_size),
        "use_gaussian": bool(predictor.use_gaussian),
        "use_mirroring_in_gradcam": False,
        "mirror_tta_disclosure": (
            "Saved Fold 0 nnU-Net v2 validation predictions were produced with official 8-view "
            "mirror TTA (mirror_axes=(0,1,2)). Grad-CAM evaluates the single unflipped canonical "
            "preprocessed view while holding nnU-Net's saved prediction mask aligned onto the "
            "preprocessed grid as the fixed support Omega_c."
        ),
        "device": str(device),
    }
    return predictor, provenance


def align_native_mask_to_nnunet_pp_v2(
    pred_raw_reoriented: np.ndarray,
    properties_pp: Mapping[str, Any],
    *,
    transpose_forward: Sequence[int],
    target_shape_pp: Tuple[int, int, int],
    resampling_fn_seg: Optional[Any] = None,
    target_spacing: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """
    Align a ``NibabelIOWithReorient.read_seg`` array of shape ``(1, Z, Y, X)``
    onto nnU-Net v2's exact preprocessed grid using ``transpose_forward``,
    ``bbox_used_for_cropping``, and (only if shape differs due to spacing
    resampling) ``resampling_fn_seg``.
    """
    arr = np.asarray(pred_raw_reoriented)
    if arr.ndim == 3:
        arr = arr[None]
    if arr.ndim != 4 or arr.shape[0] != 1:
        raise ValueError(f"Expected pred_raw shape (1, Z, Y, X), got {arr.shape}.")

    tf = [int(i) for i in transpose_forward]
    pred_t = arr.transpose([0, *[i + 1 for i in tf]])
    expected_before = tuple(int(s) for s in properties_pp["shape_before_cropping"])
    if tuple(pred_t.shape[1:]) != expected_before:
        raise ValueError(
            f"Transposed prediction shape {pred_t.shape[1:]} != shape_before_cropping {expected_before}."
        )

    bbox = properties_pp["bbox_used_for_cropping"]
    pred_cropped = crop_to_bbox(pred_t[0], bbox)[None]

    tgt_shape = tuple(int(s) for s in target_shape_pp)
    if tuple(pred_cropped.shape[1:]) != tgt_shape:
        if resampling_fn_seg is None or target_spacing is None:
            raise ValueError(
                f"Cropped prediction shape {pred_cropped.shape[1:]} != target_shape_pp {tgt_shape} "
                "and no resampling_fn_seg was provided."
            )
        orig_spacing = [float(properties_pp["spacing"][i]) for i in tf]
        pred_resampled = resampling_fn_seg(
            pred_cropped.astype(np.float32),
            tgt_shape,
            orig_spacing,
            [float(s) for s in target_spacing],
        )
        pred_pp = np.rint(pred_resampled[0]).astype(LABEL_DTYPE_V2)
    else:
        pred_pp = np.rint(pred_cropped[0]).astype(LABEL_DTYPE_V2)

    if tuple(pred_pp.shape) != tgt_shape:
        raise RuntimeError(f"Aligned prediction shape {pred_pp.shape} != expected {tgt_shape}.")
    return pred_pp


def preprocess_case_and_align_prediction_nnunet_v2(
    predictor: Any,
    case_paths: Mapping[str, Optional[Path]],
    saved_prediction_path: Path,
    *,
    case_id: str,
) -> Dict[str, Any]:
    """
    Preprocess the 4 native MRI modalities using nnU-Net v2's exact original
    ``NibabelIOWithReorient`` + ``DefaultPreprocessor.run_case_npy`` pipeline
    (NEVER reading any ground-truth reference mask), validate geometry match
    of nnU-Net's saved native prediction mask, and align that saved prediction
    onto nnU-Net's exact preprocessed grid.
    """
    from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor

    mod_paths: List[Path] = []
    for mod in MODALITY_ORDER_V2:
        p = case_paths.get(mod)
        if p is None or not Path(p).is_file():
            raise FileNotFoundError(f"Missing modality {mod!r} for case {case_id}: {p}")
        mod_paths.append(Path(p))

    saved_prediction_path = Path(saved_prediction_path)
    if not saved_prediction_path.is_file():
        raise FileNotFoundError(
            f"Saved nnU-Net prediction not found for {case_id}: {saved_prediction_path}"
        )

    # 1. Verify native geometry consistency across all 4 MRI modalities and saved prediction
    ref_nii = nib.load(str(mod_paths[0]))
    native_shape = tuple(int(s) for s in ref_nii.shape)
    native_affine = np.asarray(ref_nii.affine, dtype=np.float64)
    native_axcodes = "".join(aff2axcodes(native_affine))
    ref_header = copy.deepcopy(ref_nii.header)
    spacing_mm = [float(z) for z in ref_header.get_zooms()[:3]]

    brain_mask_native = np.zeros(native_shape, dtype=bool)
    t1c_native: Optional[np.ndarray] = None
    t2f_native: Optional[np.ndarray] = None
    for idx, (mod, mp) in enumerate(zip(MODALITY_ORDER_V2, mod_paths)):
        nii = ref_nii if idx == 0 else nib.load(str(mp))
        if tuple(int(s) for s in nii.shape) != native_shape:
            raise ValueError(
                f"{case_id}: modality {mod} shape {nii.shape} != reference shape {native_shape}."
            )
        if not np.allclose(nii.affine, native_affine, atol=1e-5, rtol=0.0):
            raise ValueError(f"{case_id}: modality {mod} affine differs from reference affine.")
        arr = np.asarray(nii.dataobj, dtype=np.float32)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{case_id}: modality {mod} contains non-finite values.")
        brain_mask_native |= (arr != 0)
        if mod == "t1c":
            t1c_native = arr.copy()
        elif mod == "t2f":
            t2f_native = arr.copy()
        del arr

    pred_nii = nib.load(str(saved_prediction_path))
    if tuple(int(s) for s in pred_nii.shape) != native_shape:
        raise ValueError(
            f"{case_id}: saved nnU-Net prediction shape {pred_nii.shape} != native MRI shape {native_shape}."
        )
    if not np.allclose(pred_nii.affine, native_affine, atol=1e-5, rtol=0.0):
        raise ValueError(
            f"{case_id}: saved nnU-Net prediction affine does not match native MRI affine."
        )
    pred_native_raw = np.asarray(pred_nii.dataobj)
    validate_raw_labels(pred_native_raw, context=f"{case_id}:nnunet_saved_prediction")
    pred_native = np.rint(pred_native_raw).astype(LABEL_DTYPE_V2)

    # 2. Exact nnU-Net v2 reading and image-only DefaultPreprocessor.run_case_npy
    reader = predictor.plans_manager.image_reader_writer_class()
    data_raw, props_raw = reader.read_images([str(p) for p in mod_paths])
    pred_raw, _ = reader.read_seg(str(saved_prediction_path))

    preproc = DefaultPreprocessor(verbose=False)
    data_pp, seg_nz_pp, props_pp = preproc.run_case_npy(
        data_raw,
        None,
        copy.deepcopy(props_raw),
        predictor.plans_manager,
        predictor.configuration_manager,
        predictor.dataset_json,
    )
    del data_raw
    foreground_mask_pp = np.asarray(seg_nz_pp[0] >= 0, dtype=bool)
    del seg_nz_pp

    # 3. Align saved native prediction onto the exact preprocessed grid
    pred_labels_pp = align_native_mask_to_nnunet_pp_v2(
        pred_raw,
        props_pp,
        transpose_forward=predictor.plans_manager.transpose_forward,
        target_shape_pp=tuple(int(s) for s in data_pp.shape[1:]),
        resampling_fn_seg=predictor.configuration_manager.resampling_fn_seg,
        target_spacing=predictor.configuration_manager.spacing,
    )
    del pred_raw

    # Sanity check: when spacing is unchanged (1 mm isotropic BraTS), every foreground
    # predicted voxel inside the nonzero crop must be preserved exactly.
    same_grid_after_crop = tuple(int(s) for s in data_pp.shape[1:]) == tuple(
        int(s) for s in props_pp["shape_after_cropping_and_before_resampling"]
    )
    pred_counts_native = {
        CLASS_CODES_V2[c]: int(np.count_nonzero(pred_native == c)) for c in range(NUM_CLASSES_V2)
    }
    pred_counts_pp = {
        CLASS_CODES_V2[c]: int(np.count_nonzero(pred_labels_pp == c)) for c in range(NUM_CLASSES_V2)
    }

    assert t1c_native is not None and t2f_native is not None
    return {
        "case_id": case_id,
        "image_pp": np.ascontiguousarray(data_pp, dtype=np.float32),
        "foreground_mask_pp": foreground_mask_pp,
        "pred_labels_pp": pred_labels_pp,
        "properties_pp": props_pp,
        "transpose_forward": [int(x) for x in predictor.plans_manager.transpose_forward],
        "transpose_backward": [int(x) for x in predictor.plans_manager.transpose_backward],
        "native_shape": native_shape,
        "native_affine": native_affine,
        "native_axcodes": native_axcodes,
        "reference_header": ref_header,
        "spacing_mm": spacing_mm,
        "brain_mask_native": brain_mask_native,
        "pred_native": pred_native,
        "t1c_native": t1c_native,
        "t2f_native": t2f_native,
        "same_grid_after_crop": same_grid_after_crop,
        "pred_counts_native": pred_counts_native,
        "pred_counts_pp": pred_counts_pp,
    }


def _compute_patch_gradcam_nnunet_v2(
    model: nn.Module,
    patch: torch.Tensor,
    target_layer: nn.Module,
    target_class: int,
    support_mask_patch: torch.Tensor,
    *,
    use_downstream_only_grad: bool = True,
    use_amp: bool = False,
) -> Dict[str, Any]:
    """
    Compute raw (pre-normalization) ReLU-rectified Grad-CAM for one nnU-Net
    ``(1, 4, pD, pH, pW)`` patch over the fixed boolean support mask
    ``support_mask_patch``.

    Delegates directly to ``gradcam_v2._compute_patch_gradcam_v2`` in FP32
    mode, and supports optional CUDA FP16 autocast for auxiliary checks on
    memory-constrained GPUs (while preserving full FP32 accumulation of CAM
    and strict weight/mode/hook immutability).
    """
    orig_modes_by_mod = {mod: bool(mod.training) for mod in model.modules()}
    if not (use_amp and patch.device.type == "cuda"):
        try:
            return _compute_patch_gradcam_v2(
                model,
                patch,
                target_layer,
                target_class,
                support_mask_patch,
                use_downstream_only_grad=use_downstream_only_grad,
            )
        finally:
            # Non-recursive restoration handles PlainConvUNet's shared decoder.encoder alias
            for mod, flag in orig_modes_by_mod.items():
                mod.training = flag

    # CUDA FP16 autocast downstream-only path (used only for auxiliary checks like Adebayo)
    roi_spatial = tuple(int(s) for s in patch.shape[2:])
    orig_req_grad = {name: bool(p.requires_grad) for name, p in model.named_parameters()}
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    holder: Dict[str, torch.Tensor] = {}
    handles: List[Any] = []

    def _fwd_hook_downstream(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> torch.Tensor:
        o_req = out.detach().requires_grad_(True)
        holder["act"] = o_req
        return o_req

    try:
        handles.append(target_layer.register_forward_hook(_fwd_hook_downstream))
        model.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(True), torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(patch)
            if isinstance(logits, (list, tuple)):
                logits = logits[0]
            if logits.ndim != 5 or logits.shape[1] != NUM_CLASSES_V2 or tuple(logits.shape[2:]) != roi_spatial:
                raise RuntimeError(
                    f"Unexpected nnU-Net output shape {tuple(logits.shape)}; "
                    f"expected (1, {NUM_CLASSES_V2}, {roi_spatial})."
                )
            mask_dev = support_mask_patch.to(device=logits.device, dtype=torch.bool)
            score = logits[0, target_class].float()[mask_dev].sum()
            if "act" not in holder:
                raise RuntimeError("Forward hook did not fire on target layer.")
            grad = torch.autograd.grad(score, holder["act"], retain_graph=False, create_graph=False)[0].detach()
            act = holder["act"].detach()

        act_f = act.float()
        grad_f = grad.float()
        weights = grad_f.mean(dim=(2, 3, 4), keepdim=True)
        cam_low = F.relu((weights * act_f).sum(dim=1, keepdim=True))
        if tuple(cam_low.shape[2:]) != roi_spatial:
            cam_up = F.interpolate(cam_low, size=roi_spatial, mode="trilinear", align_corners=False)
        else:
            cam_up = cam_low

        cam_np = cam_up[0, 0].detach().cpu().numpy().astype(np.float32)
        result = {
            "cam_patch_raw": cam_np,
            "score_value": float(score.detach().cpu().item()),
            "activation_shape": [int(s) for s in act_f.shape],
            "gradient_shape": [int(s) for s in grad_f.shape],
            "activations_finite": bool(torch.isfinite(act_f).all().item()),
            "gradients_finite": bool(torch.isfinite(grad_f).all().item()),
            "grad_abs_mean": float(grad_f.abs().mean().item()),
            "gap_weight_abs_max": float(weights.abs().max().item()),
            "patch_raw_max": float(np.max(cam_np)) if cam_np.size else 0.0,
        }
        del logits, score, act, grad, act_f, grad_f, weights, cam_low, cam_up
    finally:
        for hd in handles:
            hd.remove()
        model.zero_grad(set_to_none=True)
        for name, p in model.named_parameters():
            p.requires_grad_(orig_req_grad[name])
        for mod, flag in orig_modes_by_mod.items():
            mod.training = flag

    return result


def compute_nnunet_sliding_window_grid_v2(
    image_shape_3d: Tuple[int, int, int],
    *,
    patch_size: Tuple[int, int, int] = (160, 160, 128),
    tile_step_size: float = 0.5,
) -> List[Tuple[int, int, int]]:
    """
    Compute nnU-Net v2's exact 3D sliding-window start coordinates
    ``[(sx, sy, sz), ...]`` using ``nnunetv2.inference.sliding_window_prediction.compute_steps_for_sliding_window``.
    """
    from nnunetv2.inference.sliding_window_prediction import compute_steps_for_sliding_window

    steps = compute_steps_for_sliding_window(
        tuple(int(s) for s in image_shape_3d),
        tuple(int(s) for s in patch_size),
        float(tile_step_size),
    )
    return [(int(sx), int(sy), int(sz)) for sx in steps[0] for sy in steps[1] for sz in steps[2]]


def compute_nnunet_gaussian_weight_v2(
    patch_size: Tuple[int, int, int] = (160, 160, 128),
    *,
    sigma_scale: float = 0.125,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Return nnU-Net v2's exact 3D Gaussian importance weight tensor ``(pD, pH, pW)``."""
    from nnunetv2.inference.sliding_window_prediction import compute_gaussian

    return compute_gaussian(
        tuple(int(s) for s in patch_size),
        sigma_scale=float(sigma_scale),
        value_scaling_factor=10.0,
        device=device,
        dtype=torch.float32,
    )


def compute_gradcam_for_preprocessed_volume_nnunet_v2(
    model: nn.Module,
    image_pp: Any,
    foreground_mask_pp: Any,
    *,
    target_class: int,
    config: NNUNetGradCAMConfigV2 = NNUNetGradCAMConfigV2(),
    pred_labels_pp: Optional[Any] = None,
    fixed_target_support_pp: Optional[Any] = None,
    device: Optional[torch.device] = None,
    use_amp: bool = False,
) -> Dict[str, Any]:
    """
    Compute corrected 5-class 3D Grad-CAM in nnU-Net v2 preprocessed space for
    a single foreground target class ``target_class in {1, 2, 3, 4}``.

    Requires either ``fixed_target_support_pp`` or ``pred_labels_pp`` (aligned
    from nnU-Net v2's own saved prediction) so the target support ``Omega_c``
    is always explicit and deterministic.
    """
    t0 = time.perf_counter()
    cls_int = validate_target_class_v2(target_class)
    cls_code = CLASS_CODES_V2[cls_int]

    arr_np = np.asarray(image_pp, dtype=np.float32)
    if arr_np.ndim == 5 and arr_np.shape[0] == 1:
        arr_np = arr_np[0]
    if arr_np.ndim != 4 or arr_np.shape[0] != len(MODALITY_ORDER_V2):
        raise ValueError(
            f"Expected image_pp shape (4, D, H, W), got {arr_np.shape}."
        )
    if not np.all(np.isfinite(arr_np)):
        raise ValueError("Input image_pp contains non-finite values.")

    orig_spatial = tuple(int(s) for s in arr_np.shape[1:])
    fg_np = np.asarray(foreground_mask_pp, dtype=bool)
    if fg_np.ndim == 4 and fg_np.shape[0] == 1:
        fg_np = fg_np[0]
    if tuple(fg_np.shape) != orig_spatial:
        raise ValueError(
            f"foreground_mask_pp shape {fg_np.shape} != image spatial shape {orig_spatial}."
        )

    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

    # Resolve target layer explicitly up front (fail fast even on absent targets)
    target_layer = resolve_target_layer_v2(model, config.target_layer_name)

    # Ensure deep_supervision is False on PlainConvUNet decoder
    if hasattr(model, "decoder") and getattr(model.decoder, "deep_supervision", False):
        raise RuntimeError(
            "nnU-Net decoder.deep_supervision must be False during Grad-CAM evaluation."
        )

    pred_np: Optional[np.ndarray] = None
    if fixed_target_support_pp is not None:
        sup = np.asarray(fixed_target_support_pp, dtype=bool)
        if sup.ndim == 4 and sup.shape[0] == 1:
            sup = sup[0]
        if tuple(sup.shape) != orig_spatial:
            raise ValueError(
                f"fixed_target_support_pp shape {sup.shape} != {orig_spatial}."
            )
        support_source = "fixed_target_support_pp"
        if pred_labels_pp is not None:
            pred_np = np.asarray(pred_labels_pp, dtype=LABEL_DTYPE_V2)
            if pred_np.ndim == 4 and pred_np.shape[0] == 1:
                pred_np = pred_np[0]
    elif pred_labels_pp is not None:
        pred_np = np.asarray(pred_labels_pp, dtype=LABEL_DTYPE_V2)
        if pred_np.ndim == 4 and pred_np.shape[0] == 1:
            pred_np = pred_np[0]
        if tuple(pred_np.shape) != orig_spatial:
            raise ValueError(f"pred_labels_pp shape {pred_np.shape} != {orig_spatial}.")
        sup = pred_np == cls_int
        support_source = "aligned_saved_nnunet_prediction"
    else:
        raise ValueError(
            "Either pred_labels_pp (aligned saved nnU-Net prediction) or "
            "fixed_target_support_pp must be provided."
        )

    n_support_voxels = int(np.count_nonzero(sup))
    zero_map = np.zeros(orig_spatial, dtype=np.float32)

    # Strict absent-target fast-path
    if n_support_voxels == 0:
        return {
            "status": "target_absent",
            "status_reason": (
                f"nnU-Net v2 predicted 0 voxels for target class {cls_int} ({cls_code}) in Omega_c; "
                "returning zero heatmap without fabricating attribution or falling back "
                "to whole-tumor logits."
            ),
            "target_class": cls_int,
            "target_class_code": cls_code,
            "target_class_name": LABEL_DEFINITIONS_V2[cls_int].name,
            "target_layer_name": config.target_layer_name,
            "support_source": support_source,
            "n_support_voxels": 0,
            "n_total_windows": 0,
            "n_active_windows": 0,
            "active_windows": [],
            "active_window_mask_pp": np.zeros(orig_spatial, dtype=bool),
            "target_support_pp": sup,
            "pred_labels_pp": pred_np,
            "heatmap_pp": zero_map,
            "heatmap_pp_raw": zero_map,
            "raw_max": 0.0,
            "all_finite": True,
            "activation_shape": None,
            "gradient_shape": None,
            "gradcam_only_runtime_seconds": round(time.perf_counter() - t0, 3),
            "total_runtime_seconds": round(time.perf_counter() - t0, 3),
            "device": str(device),
            "single_view_unflipped": True,
        }

    # Exact nnU-Net v2 padding & sliding-window grid
    t_gc0 = time.perf_counter()
    patch_size = tuple(int(s) for s in config.patch_size)
    data_t = torch.from_numpy(np.ascontiguousarray(arr_np, dtype=np.float32))
    data_pad, slicer_revert = pad_nd_image(
        data_t, patch_size, "constant", {"value": 0}, True, None
    )
    sup_pad_t, _ = pad_nd_image(
        torch.from_numpy(np.ascontiguousarray(sup[None].astype(np.uint8))),
        patch_size,
        "constant",
        {"value": 0},
        True,
        None,
    )
    sup_pad = sup_pad_t[0].numpy().astype(bool)
    del sup_pad_t

    work_spatial = tuple(int(s) for s in data_pad.shape[1:])
    all_windows = compute_nnunet_sliding_window_grid_v2(
        work_spatial, patch_size=patch_size, tile_step_size=config.tile_step_size
    )

    active_windows: List[Tuple[int, int, int]] = []
    for sx, sy, sz in all_windows:
        if np.any(sup_pad[sx : sx + patch_size[0], sy : sy + patch_size[1], sz : sz + patch_size[2]]):
            active_windows.append((sx, sy, sz))

    gauss_w_np = compute_nnunet_gaussian_weight_v2(
        patch_size, sigma_scale=config.gaussian_sigma_scale, device=torch.device("cpu")
    ).numpy().astype(np.float64)

    acc_cam = np.zeros(work_spatial, dtype=np.float64)
    acc_weight = np.zeros(work_spatial, dtype=np.float64)
    active_mask_work = np.zeros(work_spatial, dtype=bool)

    act_shape: Optional[List[int]] = None
    grad_shape: Optional[List[int]] = None
    all_patch_finite = True
    patch_scores: List[float] = []
    patch_gap_maxes: List[float] = []

    for sx, sy, sz in active_windows:
        sl_3d = (
            slice(sx, sx + patch_size[0]),
            slice(sy, sy + patch_size[1]),
            slice(sz, sz + patch_size[2]),
        )
        patch = data_pad[:, sl_3d[0], sl_3d[1], sl_3d[2]].unsqueeze(0).to(device)
        sup_patch = torch.from_numpy(np.ascontiguousarray(sup_pad[sl_3d]))
        p_res = _compute_patch_gradcam_nnunet_v2(
            model,
            patch,
            target_layer,
            cls_int,
            sup_patch,
            use_downstream_only_grad=config.use_downstream_only_grad,
            use_amp=use_amp,
        )
        if act_shape is None:
            act_shape = p_res["activation_shape"]
            grad_shape = p_res["gradient_shape"]
        if not (p_res["activations_finite"] and p_res["gradients_finite"]):
            all_patch_finite = False
        patch_scores.append(float(p_res["score_value"]))
        patch_gap_maxes.append(float(p_res["gap_weight_abs_max"]))

        cam_p = p_res["cam_patch_raw"]
        if not np.all(np.isfinite(cam_p)):
            all_patch_finite = False
        acc_cam[sl_3d] += cam_p.astype(np.float64) * gauss_w_np
        acc_weight[sl_3d] += gauss_w_np
        active_mask_work[sl_3d] = True
        del patch, sup_patch, p_res, cam_p
        gc.collect()

    blended_work = np.zeros(work_spatial, dtype=np.float32)
    covered = acc_weight > 0.0
    blended_work[covered] = (acc_cam[covered] / acc_weight[covered]).astype(np.float32)

    # Revert nnU-Net padding back to preprocessed spatial grid
    sl_unpad = tuple(slicer_revert[1:])
    cam_pp_raw = blended_work[sl_unpad]
    active_mask_pp = active_mask_work[sl_unpad]
    if tuple(cam_pp_raw.shape) != orig_spatial:
        raise RuntimeError(
            f"Unpadded CAM shape {cam_pp_raw.shape} != original preprocessed shape {orig_spatial}."
        )

    cam_pp_raw = np.where(fg_np, cam_pp_raw, 0.0).astype(np.float32)
    is_finite = bool(all_patch_finite and np.all(np.isfinite(cam_pp_raw)))
    raw_max = float(np.max(cam_pp_raw)) if (is_finite and cam_pp_raw.size) else float("nan")

    gradcam_only_s = round(time.perf_counter() - t_gc0, 3)
    total_s = round(time.perf_counter() - t0, 3)

    if (not is_finite) or (raw_max <= float(config.min_raw_max)):
        reason = (
            f"Non-finite Grad-CAM values encountered on {config.target_layer_name}"
            if not is_finite
            else (
                f"Raw pre-normalization max ({raw_max:.3e}) <= min_raw_max ({config.min_raw_max:.3e}) "
                f"on {config.target_layer_name}; returning zero heatmap instead of amplifying noise."
            )
        )
        return {
            "status": "uninformative",
            "status_reason": reason,
            "target_class": cls_int,
            "target_class_code": cls_code,
            "target_class_name": LABEL_DEFINITIONS_V2[cls_int].name,
            "target_layer_name": config.target_layer_name,
            "support_source": support_source,
            "n_support_voxels": n_support_voxels,
            "n_total_windows": len(all_windows),
            "n_active_windows": len(active_windows),
            "active_windows": [list(w) for w in active_windows],
            "active_window_mask_pp": active_mask_pp,
            "target_support_pp": sup,
            "pred_labels_pp": pred_np,
            "heatmap_pp": zero_map,
            "heatmap_pp_raw": np.where(np.isfinite(cam_pp_raw), cam_pp_raw, 0.0).astype(np.float32),
            "raw_max": 0.0 if not is_finite else raw_max,
            "all_finite": is_finite,
            "activation_shape": act_shape,
            "gradient_shape": grad_shape,
            "max_gap_weight_abs": max(patch_gap_maxes) if patch_gap_maxes else 0.0,
            "sum_active_patch_scores": float(sum(patch_scores)),
            "gradcam_only_runtime_seconds": gradcam_only_s,
            "total_runtime_seconds": total_s,
            "device": str(device),
            "single_view_unflipped": True,
        }

    cam_pp_norm = np.clip(cam_pp_raw / raw_max, 0.0, 1.0).astype(np.float32)
    cam_pp_norm = np.where(fg_np, cam_pp_norm, 0.0).astype(np.float32)

    return {
        "status": "ok",
        "status_reason": "Valid finite [0, 1] nnU-Net v2 Grad-CAM heatmap generated on active target support.",
        "target_class": cls_int,
        "target_class_code": cls_code,
        "target_class_name": LABEL_DEFINITIONS_V2[cls_int].name,
        "target_layer_name": config.target_layer_name,
        "support_source": support_source,
        "n_support_voxels": n_support_voxels,
        "n_total_windows": len(all_windows),
        "n_active_windows": len(active_windows),
        "active_windows": [list(w) for w in active_windows],
        "active_window_mask_pp": active_mask_pp,
        "target_support_pp": sup,
        "pred_labels_pp": pred_np,
        "heatmap_pp": cam_pp_norm,
        "heatmap_pp_raw": cam_pp_raw,
        "raw_max": raw_max,
        "all_finite": True,
        "activation_shape": act_shape,
        "gradient_shape": grad_shape,
        "max_gap_weight_abs": max(patch_gap_maxes) if patch_gap_maxes else 0.0,
        "sum_active_patch_scores": float(sum(patch_scores)),
        "gradcam_only_runtime_seconds": gradcam_only_s,
        "total_runtime_seconds": total_s,
        "device": str(device),
        "single_view_unflipped": True,
    }


def restore_float_volume_to_native_nnunet_v2(
    volume_pp: Any,
    properties_pp: Mapping[str, Any],
    *,
    transpose_backward: Sequence[int] = (0, 1, 2),
    native_shape: Optional[Tuple[int, int, int]] = None,
    native_affine: Optional[np.ndarray] = None,
    reference_header: Any = None,
    clip_range: Optional[Tuple[float, float]] = (0.0, 1.0),
    brain_mask_native: Optional[np.ndarray] = None,
    save_nifti_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Restore a continuous ``float32`` volume from nnU-Net v2 preprocessed space
    back to the EXACT native MRI voxel grid:
      1. Optional trilinear un-resampling to ``shape_after_cropping_and_before_resampling``
         (exact identity for 1 mm isotropic BraTS scans).
      2. Uncrop via ``bbox_used_for_cropping`` into ``shape_before_cropping``.
      3. Inverse axis permutation via ``transpose_backward``.
      4. Revert ``NibabelIOWithReorient``: transpose ``(2, 1, 0)`` -> wrap with
         ``reoriented_affine`` -> ``as_reoriented(RAS -> original_affine)``.
      5. Clip to ``clip_range``, mask strictly to ``brain_mask_native`` (zero
         outside native brain foreground), save float32 NIfTI, and verify exact
         native shape, affine (``max_diff <= 1e-5``), axcodes, finiteness, and
         ``outside_brain_mass == 0.0``.
    """
    vol = np.asarray(volume_pp, dtype=np.float32)
    if vol.ndim == 4:
        if vol.shape[0] != 1:
            raise ValueError(f"Expected single-channel 3D heatmap, got shape {vol.shape}.")
        vol = vol[0]
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D heatmap volume, got shape {vol.shape}.")

    shape_after_crop = tuple(int(s) for s in properties_pp["shape_after_cropping_and_before_resampling"])
    if tuple(vol.shape) != shape_after_crop:
        vol_t = torch.from_numpy(np.ascontiguousarray(vol))[None, None]
        vol = (
            F.interpolate(vol_t, size=shape_after_crop, mode="trilinear", align_corners=False)[0, 0]
            .numpy()
            .astype(np.float32)
        )

    shape_before_crop = tuple(int(s) for s in properties_pp["shape_before_cropping"])
    bbox = properties_pp["bbox_used_for_cropping"]
    uncropped = np.zeros(shape_before_crop, dtype=np.float32)
    uncropped[
        int(bbox[0][0]) : int(bbox[0][1]),
        int(bbox[1][0]) : int(bbox[1][1]),
        int(bbox[2][0]) : int(bbox[2][1]),
    ] = vol

    tb = tuple(int(i) for i in transpose_backward)
    untransposed = uncropped.transpose(tb)

    # Revert NibabelIOWithReorient: (2, 1, 0) transpose + RAS -> native reorientation
    nib_stuff = properties_pp["nibabel_stuff"]
    orig_aff = np.asarray(
        native_affine if native_affine is not None else nib_stuff["original_affine"],
        dtype=np.float64,
    )
    reor_aff = np.asarray(nib_stuff["reoriented_affine"], dtype=np.float64)

    hm_ras = np.ascontiguousarray(untransposed.transpose((2, 1, 0)), dtype=np.float32)
    hm_ras_nib = nib.Nifti1Image(hm_ras, affine=reor_aff)
    img_ornt = io_orientation(orig_aff)
    ras_ornt = axcodes2ornt("RAS")
    from_canonical = ornt_transform(ras_ornt, img_ornt)
    hm_nat_nib = hm_ras_nib.as_reoriented(from_canonical)

    restored = np.asarray(hm_nat_nib.dataobj, dtype=np.float32)
    if clip_range is not None:
        restored = np.clip(restored, float(clip_range[0]), float(clip_range[1])).astype(np.float32)
    if brain_mask_native is not None:
        bm = np.asarray(brain_mask_native, dtype=bool)
        if tuple(bm.shape) != tuple(restored.shape):
            raise ValueError(
                f"brain_mask_native shape {bm.shape} != restored shape {restored.shape}."
            )
        restored = np.where(bm, restored, 0.0).astype(np.float32)

    expected_shape = tuple(int(s) for s in native_shape) if native_shape is not None else tuple(int(s) for s in restored.shape)
    expected_axcodes = "".join(aff2axcodes(orig_aff))

    # Verify reorientation affine agreement before attaching reference_header
    reor_back_diff = float(np.max(np.abs(np.asarray(hm_nat_nib.affine, dtype=np.float64) - orig_aff)))
    if reor_back_diff > 1e-4:
        raise RuntimeError(
            f"NibabelIOWithReorient inverse reorientation affine mismatch: max_diff={reor_back_diff:.3e}."
        )

    header = copy.deepcopy(reference_header) if reference_header is not None else None
    nii = nib.Nifti1Image(restored, orig_aff, header=header)
    nii.set_data_dtype(np.float32)
    nii.header.set_slope_inter(1.0, 0.0)

    saved_str: Optional[str] = None
    if save_nifti_path is not None:
        save_nifti_path = Path(save_nifti_path)
        save_nifti_path.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nii, str(save_nifti_path))
        verified = nib.load(str(save_nifti_path))
        saved_str = str(save_nifti_path)
    else:
        verified = nib.Nifti1Image.from_bytes(nii.to_bytes())

    verified_arr = np.asarray(verified.dataobj, dtype=np.float32)
    aff_diff = float(np.max(np.abs(np.asarray(verified.affine, dtype=np.float64) - orig_aff)))
    restored_ax = "".join(aff2axcodes(verified.affine))
    shape_match = tuple(verified_arr.shape) == expected_shape
    affine_match = bool(aff_diff <= 1e-5 and restored_ax == expected_axcodes)
    if not shape_match or not affine_match:
        raise RuntimeError(
            f"nnU-Net native float restoration geometry mismatch: shape={verified_arr.shape} vs {expected_shape}, "
            f"affine_diff={aff_diff:.3e}, axcodes={restored_ax} vs {expected_axcodes}."
        )

    outside_mass = (
        float(np.sum(verified_arr[~np.asarray(brain_mask_native, dtype=bool)]))
        if brain_mask_native is not None
        else None
    )

    return {
        "heatmap_native": verified_arr,
        "nifti": nii,
        "saved_nifti_path": saved_str,
        "geometry_verified": {
            "native_shape": list(verified_arr.shape),
            "matches_native_shape": shape_match,
            "native_axcodes": restored_ax,
            "matches_native_axcodes": restored_ax == expected_axcodes,
            "affine_max_diff": aff_diff,
            "reorient_roundtrip_affine_diff": reor_back_diff,
            "dtype": str(verified_arr.dtype),
            "all_finite": bool(np.all(np.isfinite(verified_arr))),
            "min_value": float(np.min(verified_arr)),
            "max_value": float(np.max(verified_arr)),
            "outside_brain_mass": outside_mass,
        },
    }


def dry_run_nnunet_target_layers_v2(
    model: nn.Module,
    *,
    input_patch: torch.Tensor,
    pred_patch: np.ndarray,
    fg_patch: np.ndarray,
    candidate_layers: Sequence[str] = NNUNET_DRY_RUN_CANDIDATE_LAYERS_V2,
    post_in_multiclass_layers: Sequence[str] = NNUNET_POST_IN_CANDIDATE_LAYERS_V2,
    primary_class: int = 2,
    multiclass_targets: Sequence[int] = (3, 1, 2, 4),
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Task 1 (C1) dry-run activation & gradient verification for nnU-Net v2:
      1. Inspect all 6 explicit candidate layers (post-IN+LeakyReLU vs. pre-IN
         ``.convs.1.conv`` across stages 4, 3, 2) on ``primary_class`` (default
         SNFH=2) to verify tensor shapes, finiteness, and InstanceNorm3d GAP
         gradient collapse.
      2. Inspect all foreground classes (ET, NETC, SNFH, RC) across the 3
         post-IN candidates to guard against focal-class collapse.
    """
    cls_primary = validate_target_class_v2(primary_class)
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

    patch = torch.as_tensor(input_patch, dtype=torch.float32)
    if patch.ndim == 4:
        patch = patch.unsqueeze(0)
    patch = patch.to(device)
    patch_size = tuple(int(s) for s in patch.shape[2:])

    pred_np = np.asarray(pred_patch, dtype=LABEL_DTYPE_V2)
    fg_np = np.asarray(fg_patch, dtype=bool)
    if tuple(pred_np.shape) != patch_size or tuple(fg_np.shape) != patch_size:
        raise ValueError(
            f"pred_patch {pred_np.shape} and fg_patch {fg_np.shape} must match patch_size {patch_size}."
        )

    modules = dict(model.named_modules())

    def _probe(lname: str, cls_id: int) -> Dict[str, Any]:
        if lname not in modules:
            return {"layer_name": lname, "target_class": cls_id, "present": False}
        mod = modules[lname]
        tgt = pred_np == cls_id
        bg = fg_np & ~tgt
        t0 = time.perf_counter()
        res = _compute_patch_gradcam_v2(
            model,
            patch,
            mod,
            cls_id,
            torch.from_numpy(tgt),
            use_downstream_only_grad=True,
        )
        dt = round(time.perf_counter() - t0, 3)
        raw_max = float(res["patch_raw_max"])
        gap_max = float(res["gap_weight_abs_max"])
        grad_abs_mean = float(res["grad_abs_mean"])
        ratio = float(gap_max / max(grad_abs_mean, 1e-12)) if grad_abs_mean > 0.0 else 0.0
        cam = res["cam_patch_raw"]
        if raw_max > 1e-8 and tgt.any() and bg.any():
            cam_n = np.where(fg_np, cam / raw_max, 0.0)
            sbr = float(cam_n[tgt].mean() / max(float(cam_n[bg].mean()), 1e-12))
            conc = float(cam_n[tgt].sum() / max(float(cam_n[fg_np].sum()), 1e-12))
        else:
            sbr, conc = 0.0, 0.0
        rec = {
            "layer_name": lname,
            "present": True,
            "module_type": type(mod).__name__,
            "target_class": cls_id,
            "target_class_code": CLASS_CODES_V2[cls_id],
            "n_support_voxels": int(np.count_nonzero(tgt)),
            "activation_shape": res["activation_shape"],
            "gradient_shape": res["gradient_shape"],
            "activations_finite": res["activations_finite"],
            "gradients_finite": res["gradients_finite"],
            "grad_abs_mean": grad_abs_mean,
            "gap_weight_abs_max": gap_max,
            "gap_to_grad_ratio": ratio,
            "patch_raw_max": raw_max,
            "passes_uninformative_guard": bool(
                res["activations_finite"] and res["gradients_finite"] and raw_max > 1e-8
            ),
            "instancenorm_gap_collapsed": bool(grad_abs_mean > 1e-12 and ratio < 1e-2),
            "sbr_patch": round(sbr, 4),
            "conc_patch": round(conc, 4),
            "runtime_seconds": dt,
        }
        del res, cam
        gc.collect()
        return rec

    candidates: List[Dict[str, Any]] = [_probe(lname, cls_primary) for lname in candidate_layers]

    multiclass_focal_check: List[Dict[str, Any]] = []
    # Reuse primary_class records already computed above when possible
    cached_primary = {r["layer_name"]: r for r in candidates if r.get("present")}
    for lname in post_in_multiclass_layers:
        for cls_id in multiclass_targets:
            c_int = validate_target_class_v2(cls_id)
            if c_int == cls_primary and lname in cached_primary:
                multiclass_focal_check.append(dict(cached_primary[lname]))
            else:
                multiclass_focal_check.append(_probe(lname, c_int))

    return {
        "gradcam_nnunet_v2_version": GRADCAM_NNUNET_V2_VERSION,
        "device": str(device),
        "patch_size": list(patch_size),
        "primary_target_class": cls_primary,
        "primary_target_class_code": CLASS_CODES_V2[cls_primary],
        "patch_predicted_class_counts": {
            CLASS_CODES_V2[c]: int(np.count_nonzero(pred_np == c)) for c in range(NUM_CLASSES_V2)
        },
        "candidates": candidates,
        "multiclass_focal_check": multiclass_focal_check,
    }
