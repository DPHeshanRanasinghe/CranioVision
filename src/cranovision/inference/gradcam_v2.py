"""
CranioVision — Corrected 5-Class 3D Grad-CAM Engine for Frozen Attention U-Net M3E (v2).

Strictly isolated from legacy 4-class ``transforms.py``, ``grad_cam.py``,
``predict.py``, ``config.py``, and ``backend/``.

Architectural & Mathematical Design
-----------------------------------
1. Strict v2 reuse:
   - Model factory: ``build_attention_unet_v2(ATTENTION_UNET_PRESETS_V2["baseline_full_instancenorm"])``
   - Checkpoint loading: ``load_checkpoint_v2`` with verified ``manifest_structure_sha256``
     and optional checkpoint file SHA-256 verification.
   - Preprocessing: image-only ``preprocessing_v2.preprocess_loaded_case(..., include_label=False)``.
   - Prediction: ``sliding_window_v2.sliding_window_infer_v2`` (``roi_size=(128,128,128)``,
     ``overlap=0.5``, Gaussian blend).
2. Explicit named target layer (no legacy DFS auto-discovery):
   - Legacy ``find_target_layer()`` walked ``named_modules()`` in DFS order and landed on
     the ``8^3`` bottleneck (``model.1.submodule.1.submodule.1.submodule.1.submodule.conv.1.conv``).
   - Furthermore, dry-run inspection on the frozen M3E ``InstanceNorm3d`` model proves that
     hooking any pre-InstanceNorm ``*.merge.conv`` layer causes Global Average Pooled Grad-CAM
     channel weights ``alpha_k = mean(d S_c / d A_k)`` to vanish identically to float32
     rounding noise (~1e-8) because ``InstanceNorm3d`` is invariant to channel-wise additive
     constants (``sum_{x,y,z} d S_c / d A_k == 0``).
   - Default target layer is therefore ``model.1.merge`` — the full-resolution ``128^3``
     (32-channel) post-ADN (``Conv3d -> InstanceNorm3d -> Dropout -> PReLU``) decoder merge
     output immediately preceding the ``1x1x1`` classification head ``model.2.conv``.
   - Any explicit named module in ``model.named_modules()`` can be passed for dry-run
     audits or layer ablations.
3. 5-class foreground targets & strict absent-target policy:
   - Supports ``target_class in {1 (NETC), 2 (SNFH), 3 (ET), 4 (RC)}``.
   - If the fixed predicted support ``Omega_c = (pred == target_class)`` contains 0 voxels,
     returns ``status="target_absent"``, a zero native heatmap (exact native shape & affine),
     and a clear explanation. Never fabricates a heatmap or falls back to whole-tumor logits.
4. Present-target objective, patch aggregation, and uninformative-map guard:
   - Runs Grad-CAM across all active sliding-window patches containing >= 1 voxel of
     ``Omega_c``.
   - Within each active patch, computes ``S_c = sum_{x in Omega_c_patch} logit_c(x)``,
     computes exact ``d S_c / d A`` via downstream-only ``torch.autograd.grad`` (bit-for-bit
     identical to full backprop with lower RAM/CPU cost and zero parameter ``.grad``
     allocation), applies ReLU-rectified Grad-CAM, trilinearly upsamples to ``roi_size``,
     Gaussian-blends across active patches, masks to image-derived brain foreground, and
     checks ``raw_max > min_raw_max`` (default ``1e-8``) & finiteness before normalizing
     to ``[0, 1]``.
   - Supports passing an explicit ``fixed_target_support_pp`` boolean mask in preprocessed
     space so parameter-randomization and perturbation sanity checks hold the ORIGINAL
     predicted support and scalar objective strictly fixed.
5. Exact native-space restoration:
   - ``restore_float_volume_to_native_v2`` strictly reuses ``preprocessing_v2.restore_to_native``
     (unpad -> uncrop -> optional linear un-resample -> inverse orientation) and verifies
     exact native shape, affine, axcodes, and zero mass outside brain foreground.
6. Weight & mode immutability:
   - Model executes strictly in ``eval()`` mode; hooks are always cleaned up in ``finally:``;
     original per-module ``.training`` flags and parameter ``requires_grad`` flags are
     restored identically; model weights and buffers are never modified.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from nibabel.orientations import aff2axcodes

from ..data.labels_v2 import (
    CLASS_CODES_V2,
    FOREGROUND_LABELS_V2,
    LABEL_DEFINITIONS_V2,
    NUM_CLASSES_V2,
)
from ..data.patient_splits import DEFAULT_MANIFEST_PATH
from ..data.preprocessing_v2 import (
    DEFAULT_PREPROCESS_CONFIG_V2,
    LABEL_DTYPE_V2,
    MODALITY_ORDER_V2,
    PreprocessConfigV2,
    load_case_v2,
    load_verified_manifest_v2,
    preprocess_loaded_case,
    restore_to_native,
)
from ..training.checkpoints_v2 import load_checkpoint_v2
from ..training.smoke_test_v2 import (
    ATTENTION_UNET_PRESETS_V2,
    build_attention_unet_v2,
)
from .sliding_window_v2 import (
    SlidingWindowConfigV2,
    compute_window_starts_1d,
    make_blend_weight_3d,
    sliding_window_infer_v2,
)

GRADCAM_V2_VERSION = "cranovision_gradcam_v2.0.0"

# Verified M3E baseline_full_instancenorm decoder & bottleneck module names
DEFAULT_TARGET_LAYER_V2 = "model.1.merge"
DECODER_HALF_RES_POST_ADN_LAYER_V2 = "model.1.submodule.1.merge"
DECODER_FULL_RES_PRE_IN_LAYER_V2 = "model.1.merge.conv"
DECODER_HALF_RES_PRE_IN_LAYER_V2 = "model.1.submodule.1.merge.conv"
BOTTLENECK_POST_ADN_LAYER_V2 = (
    "model.1.submodule.1.submodule.1.submodule.1.submodule.conv.1"
)
BOTTLENECK_PRE_IN_LEGACY_LAYER_V2 = (
    "model.1.submodule.1.submodule.1.submodule.1.submodule.conv.1.conv"
)

DRY_RUN_CANDIDATE_LAYERS_V2: Tuple[str, ...] = (
    DEFAULT_TARGET_LAYER_V2,
    DECODER_FULL_RES_PRE_IN_LAYER_V2,
    DECODER_HALF_RES_POST_ADN_LAYER_V2,
    DECODER_HALF_RES_PRE_IN_LAYER_V2,
    BOTTLENECK_POST_ADN_LAYER_V2,
    BOTTLENECK_PRE_IN_LEGACY_LAYER_V2,
)

M3E_EXPECTED_CHECKPOINT_SHA256 = (
    "469023f6bdd36877f8ecde3dbff91280a5c7c05e61da3efb9a5696f5f458d600"
)


@dataclass(frozen=True)
class GradCAMConfigV2:
    """Explicit configuration for corrected 5-class 3D Grad-CAM (v2)."""

    target_layer_name: str = DEFAULT_TARGET_LAYER_V2
    sw_config: SlidingWindowConfigV2 = SlidingWindowConfigV2(
        roi_size=(128, 128, 128),
        overlap=0.5,
        blend_mode="gaussian",
        sigma_scale=0.125,
        sw_batch_size=1,
        use_amp=False,
    )
    min_raw_max: float = 1e-8
    use_downstream_only_grad: bool = True

    def __post_init__(self) -> None:
        if not self.target_layer_name or not isinstance(self.target_layer_name, str):
            raise ValueError(
                f"target_layer_name must be a non-empty module path, got {self.target_layer_name!r}."
            )
        if float(self.min_raw_max) <= 0.0:
            raise ValueError(f"min_raw_max must be > 0, got {self.min_raw_max}.")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "gradcam_v2_version": GRADCAM_V2_VERSION,
            "target_layer_name": self.target_layer_name,
            "min_raw_max": float(self.min_raw_max),
            "use_downstream_only_grad": bool(self.use_downstream_only_grad),
            "sw_config": self.sw_config.to_dict(),
        }


def compute_sha256_file_v2(path: Path) -> str:
    """Compute hex SHA-256 checksum of a file in streaming 1 MiB chunks."""
    h = hashlib.sha256()
    with open(Path(path), "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_target_class_v2(target_class: int) -> int:
    """Ensure ``target_class`` is one of the 4 BraTS-GLI 2024 foreground classes ``{1, 2, 3, 4}``."""
    cls_int = int(target_class)
    if cls_int not in FOREGROUND_LABELS_V2:
        raise ValueError(
            f"target_class must be one of foreground classes {FOREGROUND_LABELS_V2} "
            f"(1=NETC, 2=SNFH, 3=ET, 4=RC); got {target_class!r}."
        )
    return cls_int


def resolve_target_layer_v2(model: nn.Module, layer_name: str) -> nn.Module:
    """
    Explicitly resolve a named module from ``model.named_modules()``.

    Refuses implicit DFS guessing so the exact spatial resolution and
    normalization boundary of the Grad-CAM feature map are always explicit.
    """
    modules = dict(model.named_modules())
    if layer_name not in modules:
        merge_names = [n for n in modules if "merge" in n]
        raise KeyError(
            f"Target layer {layer_name!r} not found in model. "
            f"Available merge modules: {merge_names[:12]}"
        )
    return modules[layer_name]


def load_frozen_m3e_model_v2(
    checkpoint_path: Path,
    *,
    preset_name: str = "baseline_full_instancenorm",
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    expected_checkpoint_sha256: Optional[str] = M3E_EXPECTED_CHECKPOINT_SHA256,
    device: torch.device = torch.device("cpu"),
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Build the 5-class Attention U-Net (``baseline_full_instancenorm``), verify
    manifest & checkpoint SHA-256, load weights via ``load_checkpoint_v2``, and
    return ``(model.eval(), provenance_dict)``.
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

    actual_ckpt_sha = compute_sha256_file_v2(checkpoint_path)
    if expected_checkpoint_sha256 is not None and actual_ckpt_sha != expected_checkpoint_sha256:
        raise ValueError(
            f"Checkpoint SHA-256 mismatch for {checkpoint_path}: "
            f"actual={actual_ckpt_sha} != expected={expected_checkpoint_sha256}."
        )

    manifest = load_verified_manifest_v2(manifest_path)
    manifest_sha = str(manifest["manifest_structure_sha256"])

    if preset_name not in ATTENTION_UNET_PRESETS_V2:
        raise ValueError(f"Unknown model preset {preset_name!r}.")
    model = build_attention_unet_v2(ATTENTION_UNET_PRESETS_V2[preset_name]).to(device)
    ckpt = load_checkpoint_v2(
        checkpoint_path,
        model=model,
        restore_rng=False,
        map_location=device,
        expected_manifest_sha256=manifest_sha,
    )
    model.eval()

    provenance = {
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": actual_ckpt_sha,
        "checkpoint_sha256_verified": bool(
            expected_checkpoint_sha256 is None or actual_ckpt_sha == expected_checkpoint_sha256
        ),
        "manifest_id": str(manifest["manifest_id"]),
        "manifest_structure_sha256": manifest_sha,
        "model_preset": preset_name,
        "epoch": int(ckpt.get("epoch", -1)),
        "step": int(ckpt.get("step", -1)),
        "device": str(device),
    }
    return model, provenance


def _compute_patch_gradcam_v2(
    model: nn.Module,
    patch: torch.Tensor,
    target_layer: nn.Module,
    target_class: int,
    support_mask_patch: torch.Tensor,
    *,
    use_downstream_only_grad: bool = True,
) -> Dict[str, Any]:
    """
    Compute raw (pre-normalization) ReLU-rectified Grad-CAM for one ``(1, 4, rD, rH, rW)``
    patch over the fixed boolean support mask ``support_mask_patch`` ``(rD, rH, rW)``.

    Scalar objective:
        ``S_c = sum_{x in Omega_c_patch} logit_c(x)``

    Preserves model weights, buffers, original per-module ``.training`` states,
    and original parameter ``requires_grad`` flags.
    """
    roi_spatial = tuple(int(s) for s in patch.shape[2:])
    orig_modes = {name: bool(mod.training) for name, mod in model.named_modules()}
    orig_req_grad = {name: bool(p.requires_grad) for name, p in model.named_parameters()}

    model.eval()
    if use_downstream_only_grad:
        for p in model.parameters():
            p.requires_grad_(False)
    else:
        for p in model.parameters():
            p.requires_grad_(True)

    holder: Dict[str, torch.Tensor] = {}
    handles: List[Any] = []

    def _fwd_hook_downstream(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> torch.Tensor:
        o_req = out.detach().requires_grad_(True)
        holder["act"] = o_req
        return o_req

    def _fwd_hook_full(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
        holder["act"] = out

    def _bwd_hook_full(_mod: nn.Module, _gi: Any, go: Tuple[torch.Tensor, ...]) -> None:
        holder["grad"] = go[0].detach()

    try:
        if use_downstream_only_grad:
            handles.append(target_layer.register_forward_hook(_fwd_hook_downstream))
        else:
            handles.append(target_layer.register_forward_hook(_fwd_hook_full))
            handles.append(target_layer.register_full_backward_hook(_bwd_hook_full))

        model.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(True):
            logits = model(patch)
            if logits.ndim != 5 or logits.shape[1] != NUM_CLASSES_V2 or tuple(logits.shape[2:]) != roi_spatial:
                raise RuntimeError(
                    f"Unexpected model output shape {tuple(logits.shape)}; "
                    f"expected (1, {NUM_CLASSES_V2}, {roi_spatial})."
                )
            mask_dev = support_mask_patch.to(device=logits.device, dtype=torch.bool)
            score = logits[0, target_class][mask_dev].sum()
            if use_downstream_only_grad:
                if "act" not in holder:
                    raise RuntimeError("Forward hook did not fire on target layer.")
                grad = torch.autograd.grad(score, holder["act"], retain_graph=False, create_graph=False)[0].detach()
                act = holder["act"].detach()
            else:
                score.backward()
                if "act" not in holder or "grad" not in holder:
                    raise RuntimeError("Forward/backward hooks did not fire on target layer.")
                act = holder["act"].detach()
                grad = holder["grad"].detach()

        act_f = act.float()
        grad_f = grad.float()
        weights = grad_f.mean(dim=(2, 3, 4), keepdim=True)  # (1, K, 1, 1, 1)
        cam_low = F.relu((weights * act_f).sum(dim=1, keepdim=True))  # (1, 1, d, h, w)
        if tuple(cam_low.shape[2:]) != roi_spatial:
            cam_up = F.interpolate(
                cam_low, size=roi_spatial, mode="trilinear", align_corners=False
            )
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
        for name, mod in model.named_modules():
            mod.train(orig_modes[name])

    return result


def dry_run_target_layers_v2(
    model: nn.Module,
    *,
    candidate_layers: Sequence[str] = DRY_RUN_CANDIDATE_LAYERS_V2,
    patch_size: Tuple[int, int, int] = (128, 128, 128),
    target_class: int = 2,
    input_patch: Optional[torch.Tensor] = None,
    support_mask: Optional[torch.Tensor] = None,
    device: Optional[torch.device] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Dry-run activation/gradient inspection across candidate named modules on one
    3D patch. Reports activation shape ``(B, C, d, h, w)``, gradient shape,
    finiteness, ``|grad|_mean``, ``|GAP(grad)|_max`` (which exposes InstanceNorm
    zero-mean gradient cancellation on pre-ADN ``*.conv`` modules), raw CAM max,
    and per-layer wall-clock seconds.
    """
    cls_int = validate_target_class_v2(target_class)
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

    if input_patch is None:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        patch = torch.randn((1, len(MODALITY_ORDER_V2), *patch_size), generator=gen, dtype=torch.float32).to(device)
    else:
        patch = torch.as_tensor(input_patch, dtype=torch.float32)
        if patch.ndim == 4:
            patch = patch.unsqueeze(0)
        patch = patch.to(device)
        patch_size = tuple(int(s) for s in patch.shape[2:])

    if support_mask is None:
        mask = torch.ones(patch_size, dtype=torch.bool, device=device)
    else:
        mask = torch.as_tensor(support_mask, dtype=torch.bool).to(device)
        if tuple(mask.shape) != patch_size:
            raise ValueError(f"support_mask shape {tuple(mask.shape)} != patch_size {patch_size}.")

    modules = dict(model.named_modules())
    records: List[Dict[str, Any]] = []
    for lname in candidate_layers:
        if lname not in modules:
            records.append({"layer_name": lname, "present": False})
            continue
        mod = modules[lname]
        t0 = time.perf_counter()
        res = _compute_patch_gradcam_v2(
            model,
            patch,
            mod,
            cls_int,
            mask,
            use_downstream_only_grad=True,
        )
        dt = round(time.perf_counter() - t0, 3)
        raw_max = float(res["patch_raw_max"])
        gap_max = float(res["gap_weight_abs_max"])
        grad_abs_mean = float(res["grad_abs_mean"])
        gap_to_grad_ratio = (
            float(gap_max / max(grad_abs_mean, 1e-12)) if grad_abs_mean > 0.0 else 0.0
        )
        records.append(
            {
                "layer_name": lname,
                "present": True,
                "module_type": type(mod).__name__,
                "activation_shape": res["activation_shape"],
                "gradient_shape": res["gradient_shape"],
                "activations_finite": res["activations_finite"],
                "gradients_finite": res["gradients_finite"],
                "grad_abs_mean": grad_abs_mean,
                "gap_weight_abs_max": gap_max,
                "gap_to_grad_ratio": gap_to_grad_ratio,
                "patch_raw_max": raw_max,
                "passes_uninformative_guard": bool(
                    res["activations_finite"] and res["gradients_finite"] and raw_max > 1e-8
                ),
                "instancenorm_gap_collapsed": bool(
                    grad_abs_mean > 1e-12 and gap_to_grad_ratio < 1e-2
                ),
                "runtime_seconds": dt,
            }
        )
        del res
        gc.collect()

    return {
        "gradcam_v2_version": GRADCAM_V2_VERSION,
        "device": str(device),
        "patch_size": list(patch_size),
        "target_class": cls_int,
        "target_class_code": CLASS_CODES_V2[cls_int],
        "n_support_voxels": int(mask.sum().item()),
        "candidates": records,
    }


def _pad_volume_for_roi_v2(
    vol_5d: torch.Tensor,
    roi: Tuple[int, int, int],
) -> Tuple[torch.Tensor, List[int], List[int]]:
    """Symmetrically pad a 5D ``(1, C, D, H, W)`` tensor only along axes smaller than ``roi``."""
    orig_spatial = tuple(int(s) for s in vol_5d.shape[2:])
    pad_before: List[int] = []
    pad_after: List[int] = []
    for vs, rs in zip(orig_spatial, roi):
        if vs < rs:
            diff = rs - vs
            pb = diff // 2
            pad_before.append(pb)
            pad_after.append(diff - pb)
        else:
            pad_before.append(0)
            pad_after.append(0)
    if any(p > 0 for p in pad_before) or any(p > 0 for p in pad_after):
        pad_arg = (
            pad_before[2], pad_after[2],
            pad_before[1], pad_after[1],
            pad_before[0], pad_after[0],
        )
        padded = F.pad(vol_5d, pad_arg, mode="constant", value=0.0)
    else:
        padded = vol_5d
    return padded, pad_before, pad_after


def compute_gradcam_for_preprocessed_volume_v2(
    model: nn.Module,
    image_pp: Any,
    foreground_mask_pp: Any,
    *,
    target_class: int,
    config: GradCAMConfigV2 = GradCAMConfigV2(),
    pred_labels_pp: Optional[Any] = None,
    fixed_target_support_pp: Optional[Any] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Compute corrected 5-class 3D Grad-CAM in preprocessed space for a single
    foreground target class ``target_class in {1, 2, 3, 4}``.

    Behavior:
      - If ``fixed_target_support_pp`` is provided, uses that exact boolean
        support mask ``Omega_c`` without altering it (required for Adebayo
        parameter-randomization and perturbation checks).
      - Else if ``pred_labels_pp`` is provided, uses ``(pred_labels_pp == target_class)``.
      - Else runs ``sliding_window_infer_v2`` in ``eval()`` mode to obtain
        ``pred_labels_pp`` first.
      - If ``Omega_c`` has 0 voxels -> returns ``status="target_absent"`` with
        an all-zero heatmap and explicit explanation (never fabricates a map).
      - Otherwise runs Grad-CAM across all active sliding-window patches
        containing >= 1 voxel of ``Omega_c``, blends with Gaussian overlap
        weights, masks to ``foreground_mask_pp``, checks finiteness and
        ``raw_max > config.min_raw_max``, and normalizes to ``[0, 1]``.
    """
    t0 = time.perf_counter()
    cls_int = validate_target_class_v2(target_class)
    cls_code = CLASS_CODES_V2[cls_int]

    arr = torch.as_tensor(image_pp, dtype=torch.float32)
    if arr.ndim == 4:
        arr = arr.unsqueeze(0)
    if arr.ndim != 5 or arr.shape[0] != 1 or arr.shape[1] != len(MODALITY_ORDER_V2):
        raise ValueError(
            f"Expected image_pp shape (4, D, H, W) or (1, 4, D, H, W), got {tuple(arr.shape)}."
        )
    if not torch.isfinite(arr).all():
        raise ValueError("Input image_pp contains non-finite values.")

    orig_spatial = tuple(int(s) for s in arr.shape[2:])
    fg_np = np.asarray(foreground_mask_pp, dtype=bool)
    if fg_np.ndim == 4 and fg_np.shape[0] == 1:
        fg_np = fg_np[0]
    if tuple(fg_np.shape) != orig_spatial:
        raise ValueError(
            f"foreground_mask_pp shape {tuple(fg_np.shape)} != image spatial shape {orig_spatial}."
        )

    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

    # Resolve target layer explicitly up front (even on absent targets, fail fast on bad layer names)
    target_layer = resolve_target_layer_v2(model, config.target_layer_name)

    # Determine target support Omega_c
    pred_runtime_s = 0.0
    pred_np: Optional[np.ndarray] = None
    if fixed_target_support_pp is not None:
        sup = np.asarray(fixed_target_support_pp, dtype=bool)
        if sup.ndim == 4 and sup.shape[0] == 1:
            sup = sup[0]
        if tuple(sup.shape) != orig_spatial:
            raise ValueError(
                f"fixed_target_support_pp shape {tuple(sup.shape)} != {orig_spatial}."
            )
        support_source = "fixed_target_support_pp"
        if pred_labels_pp is not None:
            pred_np = np.asarray(pred_labels_pp, dtype=LABEL_DTYPE_V2)
            if pred_np.ndim == 4 and pred_np.shape[0] == 1:
                pred_np = pred_np[0]
    else:
        if pred_labels_pp is None:
            tp0 = time.perf_counter()
            infer_res = sliding_window_infer_v2(
                model, arr, config=config.sw_config, device=device
            )
            pred_runtime_s = round(time.perf_counter() - tp0, 3)
            pred_np = infer_res["pred_labels_pp"][0]
            support_source = "model_sliding_window_prediction"
        else:
            pred_np = np.asarray(pred_labels_pp, dtype=LABEL_DTYPE_V2)
            if pred_np.ndim == 4 and pred_np.shape[0] == 1:
                pred_np = pred_np[0]
            if tuple(pred_np.shape) != orig_spatial:
                raise ValueError(
                    f"pred_labels_pp shape {tuple(pred_np.shape)} != {orig_spatial}."
                )
            support_source = "provided_pred_labels_pp"
        sup = (pred_np == cls_int)

    n_support_voxels = int(np.count_nonzero(sup))
    zero_map = np.zeros(orig_spatial, dtype=np.float32)

    # Strict absent-target policy
    if n_support_voxels == 0:
        return {
            "status": "target_absent",
            "status_reason": (
                f"Target class {cls_int} ({cls_code}) has 0 predicted voxels in Omega_c; "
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
            "gradcam_only_runtime_seconds": round(time.perf_counter() - t0 - pred_runtime_s, 3),
            "prediction_runtime_seconds": pred_runtime_s,
            "total_runtime_seconds": round(time.perf_counter() - t0, 3),
            "device": str(device),
        }

    # Build sliding-window grid identical to sliding_window_v2
    t_gc0 = time.perf_counter()
    roi = tuple(int(s) for s in config.sw_config.roi_size)
    vol, pad_before, pad_after = _pad_volume_for_roi_v2(arr, roi)
    work_spatial = tuple(int(s) for s in vol.shape[2:])

    if any(p > 0 for p in pad_before) or any(p > 0 for p in pad_after):
        sup_work = np.pad(
            sup,
            [(pad_before[0], pad_after[0]), (pad_before[1], pad_after[1]), (pad_before[2], pad_after[2])],
            mode="constant",
            constant_values=False,
        )
    else:
        sup_work = sup

    starts_x = compute_window_starts_1d(work_spatial[0], roi[0], config.sw_config.overlap)
    starts_y = compute_window_starts_1d(work_spatial[1], roi[1], config.sw_config.overlap)
    starts_z = compute_window_starts_1d(work_spatial[2], roi[2], config.sw_config.overlap)
    all_windows: List[Tuple[int, int, int]] = [
        (sx, sy, sz) for sx in starts_x for sy in starts_y for sz in starts_z
    ]

    active_windows: List[Tuple[int, int, int]] = []
    for sx, sy, sz in all_windows:
        if np.any(sup_work[sx : sx + roi[0], sy : sy + roi[1], sz : sz + roi[2]]):
            active_windows.append((sx, sy, sz))

    blend_w_np = make_blend_weight_3d(
        roi,
        blend_mode=config.sw_config.blend_mode,
        sigma_scale=config.sw_config.sigma_scale,
        device=torch.device("cpu"),
    )[0, 0].numpy()

    acc_cam = np.zeros(work_spatial, dtype=np.float64)
    acc_weight = np.zeros(work_spatial, dtype=np.float64)
    active_mask_work = np.zeros(work_spatial, dtype=bool)

    act_shape: Optional[List[int]] = None
    grad_shape: Optional[List[int]] = None
    all_patch_finite = True
    patch_scores: List[float] = []
    patch_gap_maxes: List[float] = []

    for sx, sy, sz in active_windows:
        patch = vol[:, :, sx : sx + roi[0], sy : sy + roi[1], sz : sz + roi[2]].to(device)
        sup_patch = torch.from_numpy(
            np.ascontiguousarray(sup_work[sx : sx + roi[0], sy : sy + roi[1], sz : sz + roi[2]])
        )
        p_res = _compute_patch_gradcam_v2(
            model,
            patch,
            target_layer,
            cls_int,
            sup_patch,
            use_downstream_only_grad=config.use_downstream_only_grad,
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
        acc_cam[sx : sx + roi[0], sy : sy + roi[1], sz : sz + roi[2]] += cam_p.astype(np.float64) * blend_w_np
        acc_weight[sx : sx + roi[0], sy : sy + roi[1], sz : sz + roi[2]] += blend_w_np
        active_mask_work[sx : sx + roi[0], sy : sy + roi[1], sz : sz + roi[2]] = True
        del patch, sup_patch, p_res

    blended_work = np.zeros(work_spatial, dtype=np.float32)
    covered = acc_weight > 0.0
    blended_work[covered] = (acc_cam[covered] / acc_weight[covered]).astype(np.float32)

    # Unpad back to preprocessed grid
    sl_unpad = (
        slice(pad_before[0], pad_before[0] + orig_spatial[0]),
        slice(pad_before[1], pad_before[1] + orig_spatial[1]),
        slice(pad_before[2], pad_before[2] + orig_spatial[2]),
    )
    cam_pp_raw = blended_work[sl_unpad]
    active_mask_pp = active_mask_work[sl_unpad]

    # Mask strictly to brain foreground
    cam_pp_raw = np.where(fg_np, cam_pp_raw, 0.0).astype(np.float32)
    is_finite = bool(all_patch_finite and np.all(np.isfinite(cam_pp_raw)))
    raw_max = float(np.max(cam_pp_raw)) if (is_finite and cam_pp_raw.size) else float("nan")

    gradcam_only_s = round(time.perf_counter() - t_gc0, 3)
    total_s = round(time.perf_counter() - t0, 3)

    # Uninformative-map guard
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
            "prediction_runtime_seconds": pred_runtime_s,
            "total_runtime_seconds": total_s,
            "device": str(device),
        }

    cam_pp_norm = np.clip(cam_pp_raw / raw_max, 0.0, 1.0).astype(np.float32)
    cam_pp_norm = np.where(fg_np, cam_pp_norm, 0.0).astype(np.float32)

    return {
        "status": "ok",
        "status_reason": "Valid finite [0, 1] Grad-CAM heatmap generated on active target support.",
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
        "prediction_runtime_seconds": pred_runtime_s,
        "total_runtime_seconds": total_s,
        "device": str(device),
    }


def restore_float_volume_to_native_v2(
    volume_pp: Any,
    record: Mapping[str, Any],
    *,
    reference_header: Any = None,
    clip_range: Optional[Tuple[float, float]] = (0.0, 1.0),
    brain_mask_native: Optional[np.ndarray] = None,
    save_nifti_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Restore a preprocessed-space continuous ``float32`` volume (such as a
    Grad-CAM heatmap) back to the exact native MRI grid via
    ``preprocessing_v2.restore_to_native(..., is_label=False)``:
      ``unpad -> uncrop -> optional linear (order=1) un-resample -> inverse orientation``.

    Verifies exact native shape, affine, axcodes, finiteness, and (when
    ``brain_mask_native`` is provided) zero mass outside brain foreground.
    """
    restored = restore_to_native(volume_pp, record, is_label=False).astype(np.float32)
    if restored.ndim == 4:
        if restored.shape[0] != 1:
            raise ValueError(f"Expected single-channel 3D heatmap, got shape {restored.shape}.")
        restored = restored[0]
    if clip_range is not None:
        restored = np.clip(restored, float(clip_range[0]), float(clip_range[1])).astype(np.float32)
    if brain_mask_native is not None:
        bm = np.asarray(brain_mask_native, dtype=bool)
        if tuple(bm.shape) != tuple(restored.shape):
            raise ValueError(
                f"brain_mask_native shape {bm.shape} != restored shape {restored.shape}."
            )
        restored = np.where(bm, restored, 0.0).astype(np.float32)

    native_ip = record["image_pipeline"]["native"]
    expected_shape = tuple(int(s) for s in native_ip["shape"])
    expected_affine = np.asarray(native_ip["affine"], dtype=np.float64)
    expected_axcodes = str(native_ip["axcodes"])

    header = copy.deepcopy(reference_header) if reference_header is not None else None
    nii = nib.Nifti1Image(restored, expected_affine, header=header)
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
    aff_diff = float(np.max(np.abs(np.asarray(verified.affine, dtype=np.float64) - expected_affine)))
    restored_ax = "".join(aff2axcodes(verified.affine))
    shape_match = tuple(verified_arr.shape) == expected_shape
    affine_match = bool(aff_diff <= 1e-5 and restored_ax == expected_axcodes)
    if not shape_match or not affine_match:
        raise RuntimeError(
            f"Native float restoration geometry mismatch: shape={verified_arr.shape} vs {expected_shape}, "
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
            "dtype": str(verified_arr.dtype),
            "all_finite": bool(np.all(np.isfinite(verified_arr))),
            "min_value": float(np.min(verified_arr)),
            "max_value": float(np.max(verified_arr)),
            "outside_brain_mass": outside_mass,
        },
    }


def compute_gradcam_for_case_v2(
    model: nn.Module,
    case_paths: Mapping[str, Optional[Path]],
    *,
    case_id: str,
    target_class: int,
    config: GradCAMConfigV2 = GradCAMConfigV2(),
    preprocess_config: PreprocessConfigV2 = DEFAULT_PREPROCESS_CONFIG_V2,
    pred_labels_pp: Optional[Any] = None,
    fixed_target_support_pp: Optional[Any] = None,
    device: Optional[torch.device] = None,
    save_native_nifti_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    End-to-end image-only 5-class Grad-CAM for one case:
      1. Load ONLY the 4 MRI modalities (``include_label=False``).
      2. Run deterministic ``preprocess_loaded_case(..., include_label=False)``.
      3. Run ``compute_gradcam_for_preprocessed_volume_v2``.
      4. Restore the heatmap to the exact native MRI grid via
         ``restore_float_volume_to_native_v2``.
    """
    loaded = load_case_v2(
        case_paths,
        case_id=case_id,
        include_label=False,
        modality_order=preprocess_config.modality_order,
    )
    assert loaded.label is None, "Image-only Grad-CAM must never load reference labels."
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

    gc_res = compute_gradcam_for_preprocessed_volume_v2(
        model,
        pp_res.image,
        pp_res.foreground_mask,
        target_class=target_class,
        config=config,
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
        "case_id": case_id,
        "image_only_inference": True,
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
