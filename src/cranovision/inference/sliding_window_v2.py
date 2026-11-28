"""
CranioVision Milestone 2C.2 — Isolated Full-Volume Image-Only Five-Class
Sliding-Window Inference & Native-Space NIfTI Restoration (v2).

Isolated from legacy ``src/cranovision/inference/`` and ``backend/``.
Guarantees:
  1. Inference is strictly IMAGE-ONLY — reference labels are NEVER loaded or
     consulted during preprocessing, windowing, model execution, or native-space
     restoration.
  2. Model runs strictly in ``eval()`` mode under ``torch.no_grad()`` (restoring
     the caller's prior training mode afterward).
  3. Sliding windows guarantee 100% spatial voxel coverage (``min_coverage >= 1``)
     with configurable overlap and Gaussian (or constant) overlap blending.
  4. Outputs are validated 5-class integer masks in ``{0, 1, 2, 3, 4}``
     (``uint8``), restored to the input NIfTI's original shape, affine, and
     orientation via ``preprocessing_v2.restore_label_to_native_nifti()``.
  5. Optional reference scoring happens strictly AFTER native-space restoration.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
from nibabel.orientations import aff2axcodes

from ..data.labels_v2 import NUM_CLASSES_V2, validate_raw_labels
from ..data.preprocessing_v2 import (
    DEFAULT_PREPROCESS_CONFIG_V2,
    LABEL_DTYPE_V2,
    MODALITY_ORDER_V2,
    PreprocessConfigV2,
    load_case_v2,
    preprocess_loaded_case,
    restore_label_to_native_nifti,
)
from ..training.losses_v2 import logits_to_labels_v2, logits_to_probabilities_v2
from ..training.metrics_v2 import evaluate_case_v2

SLIDING_WINDOW_V2_VERSION = "cranovision_sw_infer_v2.0.0"


@dataclass(frozen=True)
class SlidingWindowConfigV2:
    roi_size: Tuple[int, int, int] = (128, 128, 128)
    overlap: float = 0.5
    blend_mode: str = "gaussian"
    sigma_scale: float = 0.125
    sw_batch_size: int = 1
    use_amp: bool = False

    def __post_init__(self) -> None:
        if len(self.roi_size) != 3 or any(int(s) <= 0 for s in self.roi_size):
            raise ValueError(f"roi_size must be 3 positive ints, got {self.roi_size}.")
        if not (0.0 <= float(self.overlap) < 1.0):
            raise ValueError(f"overlap must be in [0, 1), got {self.overlap}.")
        if self.blend_mode not in ("gaussian", "constant"):
            raise ValueError(f"blend_mode must be 'gaussian' or 'constant', got {self.blend_mode!r}.")
        if self.sigma_scale <= 0.0:
            raise ValueError(f"sigma_scale must be > 0, got {self.sigma_scale}.")
        if int(self.sw_batch_size) < 1:
            raise ValueError(f"sw_batch_size must be >= 1, got {self.sw_batch_size}.")

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["roi_size"] = list(self.roi_size)
        d["sliding_window_version"] = SLIDING_WINDOW_V2_VERSION
        return d


def compute_window_starts_1d(vol_len: int, roi_len: int, overlap: float) -> List[int]:
    """Return sorted start indices covering ``[0, vol_len)`` completely with windows of ``roi_len``."""
    if roi_len >= vol_len:
        return [0]
    stride = max(1, int(round(roi_len * (1.0 - float(overlap)))))
    starts = list(range(0, vol_len - roi_len + 1, stride))
    last = vol_len - roi_len
    if starts[-1] != last:
        starts.append(last)
    return starts


def make_blend_weight_3d(
    roi_size: Tuple[int, int, int],
    *,
    blend_mode: str = "gaussian",
    sigma_scale: float = 0.125,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Build strictly positive ``(1, 1, rD, rH, rW)`` overlap-blending weight tensor."""
    if blend_mode == "constant":
        return torch.ones((1, 1, *roi_size), dtype=torch.float32, device=device)
    axes = []
    for n in roi_size:
        if n == 1:
            axes.append(torch.ones(1, dtype=torch.float32, device=device))
            continue
        coords = torch.linspace(-1.0, 1.0, steps=n, dtype=torch.float32, device=device)
        sigma = max(float(sigma_scale) * 2.0, 1e-3)
        w = torch.exp(-0.5 * (coords / sigma) ** 2)
        w = torch.clamp(w, min=1e-3)
        axes.append(w)
    w3 = axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]
    return w3.unsqueeze(0).unsqueeze(0)


def sliding_window_infer_v2(
    model: nn.Module,
    image: Any,
    *,
    config: SlidingWindowConfigV2 = SlidingWindowConfigV2(),
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Run image-only 5-class 3D sliding-window inference on a preprocessed MRI volume.

    Accepts ``(4, D, H, W)`` or ``(1, 4, D, H, W)`` (numpy or torch).
    Guarantees ``model.eval()`` during inference, 100% voxel coverage, Gaussian
    or constant overlap blending, finite 5-class logits/probabilities, and valid
    ``uint8`` integer predictions in ``{0, 1, 2, 3, 4}``.
    """
    t0 = time.perf_counter()
    arr = torch.as_tensor(image, dtype=torch.float32)
    if arr.ndim == 4:
        arr = arr.unsqueeze(0)
    if arr.ndim != 5 or arr.shape[0] != 1 or arr.shape[1] != len(MODALITY_ORDER_V2):
        raise ValueError(
            f"Expected image shape (4, D, H, W) or (1, 4, D, H, W), got {tuple(arr.shape)}."
        )
    if not torch.isfinite(arr).all():
        raise ValueError("Input image to sliding_window_infer_v2 contains non-finite values.")

    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
    use_amp_eff = bool(config.use_amp and device.type == "cuda")

    orig_spatial = tuple(int(s) for s in arr.shape[2:])
    roi = tuple(int(s) for s in config.roi_size)

    # Pad symmetrically only if input volume is smaller than roi_size along any axis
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
        # F.pad order is (W_l, W_r, H_l, H_r, D_l, D_r)
        pad_arg = (
            pad_before[2], pad_after[2],
            pad_before[1], pad_after[1],
            pad_before[0], pad_after[0],
        )
        vol = torch.nn.functional.pad(arr, pad_arg, mode="constant", value=0.0)
    else:
        vol = arr

    work_spatial = tuple(int(s) for s in vol.shape[2:])
    starts_x = compute_window_starts_1d(work_spatial[0], roi[0], config.overlap)
    starts_y = compute_window_starts_1d(work_spatial[1], roi[1], config.overlap)
    starts_z = compute_window_starts_1d(work_spatial[2], roi[2], config.overlap)
    windows: List[Tuple[int, int, int]] = [
        (sx, sy, sz) for sx in starts_x for sy in starts_y for sz in starts_z
    ]

    blend_w = make_blend_weight_3d(
        roi, blend_mode=config.blend_mode, sigma_scale=config.sigma_scale, device=device
    )
    acc_logits = torch.zeros((1, NUM_CLASSES_V2, *work_spatial), dtype=torch.float32, device=device)
    acc_weights = torch.zeros((1, 1, *work_spatial), dtype=torch.float32, device=device)
    coverage = np.zeros(work_spatial, dtype=np.int32)

    was_training = model.training
    model.eval()
    eval_mode_during_infer = not model.training
    try:
        with torch.no_grad():
            for i in range(0, len(windows), config.sw_batch_size):
                chunk = windows[i : i + config.sw_batch_size]
                patches = torch.cat(
                    [
                        vol[:, :, sx : sx + roi[0], sy : sy + roi[1], sz : sz + roi[2]]
                        for (sx, sy, sz) in chunk
                    ],
                    dim=0,
                ).to(device)
                with torch.amp.autocast("cuda", enabled=use_amp_eff):
                    out = model(patches)
                out_f = out.float()
                if out_f.ndim != 5 or out_f.shape[1] != NUM_CLASSES_V2 or tuple(out_f.shape[2:]) != roi:
                    raise RuntimeError(
                        f"Model output shape {tuple(out_f.shape)} does not match expected "
                        f"({len(chunk)}, {NUM_CLASSES_V2}, {roi[0]}, {roi[1]}, {roi[2]})."
                    )
                for b_idx, (sx, sy, sz) in enumerate(chunk):
                    acc_logits[:, :, sx : sx + roi[0], sy : sy + roi[1], sz : sz + roi[2]] += (
                        out_f[b_idx : b_idx + 1] * blend_w
                    )
                    acc_weights[:, :, sx : sx + roi[0], sy : sy + roi[1], sz : sz + roi[2]] += blend_w
                    coverage[sx : sx + roi[0], sy : sy + roi[1], sz : sz + roi[2]] += 1
    finally:
        if was_training:
            model.train()

    if int(coverage.min()) < 1:
        raise RuntimeError(f"Incomplete sliding-window coverage: min_coverage={int(coverage.min())}.")

    blended_logits = (acc_logits / acc_weights).cpu()
    # Unpad back to original preprocessed grid if extra padding was applied
    blended_logits = blended_logits[
        :,
        :,
        pad_before[0] : pad_before[0] + orig_spatial[0],
        pad_before[1] : pad_before[1] + orig_spatial[1],
        pad_before[2] : pad_before[2] + orig_spatial[2],
    ]
    coverage = coverage[
        pad_before[0] : pad_before[0] + orig_spatial[0],
        pad_before[1] : pad_before[1] + orig_spatial[1],
        pad_before[2] : pad_before[2] + orig_spatial[2],
    ]

    if not torch.isfinite(blended_logits).all():
        raise RuntimeError("Non-finite logits produced by sliding_window_infer_v2.")

    probs = logits_to_probabilities_v2(blended_logits)
    pred_labels_t = logits_to_labels_v2(blended_logits)           # (1, 1, D, H, W) long
    pred_labels_np = pred_labels_t[0].numpy().astype(LABEL_DTYPE_V2)  # (1, D, H, W) uint8
    validate_raw_labels(pred_labels_np, context="sliding_window_infer_v2")

    return {
        "logits": blended_logits,
        "probabilities": probs,
        "pred_labels_pp": pred_labels_np,
        "coverage_map": coverage,
        "n_windows": len(windows),
        "window_grid": [len(starts_x), len(starts_y), len(starts_z)],
        "min_voxel_coverage": int(coverage.min()),
        "max_voxel_coverage": int(coverage.max()),
        "eval_mode_enforced": bool(eval_mode_during_infer),
        "blend_mode": config.blend_mode,
        "overlap": float(config.overlap),
        "roi_size": list(roi),
        "unique_pred_labels": sorted(int(v) for v in np.unique(pred_labels_np).tolist()),
        "runtime_seconds": round(time.perf_counter() - t0, 3),
    }


def predict_case_to_native_v2(
    model: nn.Module,
    case_paths: Mapping[str, Optional[Path]],
    *,
    case_id: str,
    sw_config: SlidingWindowConfigV2 = SlidingWindowConfigV2(),
    preprocess_config: PreprocessConfigV2 = DEFAULT_PREPROCESS_CONFIG_V2,
    device: Optional[torch.device] = None,
    save_native_nifti_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Full image-only inference pipeline for one case:
      1. Load ONLY the 4 MRI modalities (``include_label=False`` — seg NEVER read).
      2. Deterministic ``preprocessing_v2`` (image-only).
      3. Full-volume 5-class sliding-window inference in ``eval()`` mode.
      4. Restore predicted 5-class label map to the input NIfTI's original
         shape, affine, and orientation via ``restore_label_to_native_nifti()``.
    """
    loaded = load_case_v2(
        case_paths,
        case_id=case_id,
        include_label=False,
        modality_order=preprocess_config.modality_order,
    )
    assert loaded.label is None, "Image-only inference must never load reference labels."
    pp_res = preprocess_loaded_case(loaded, include_label=False, config=preprocess_config)
    assert pp_res.label is None and pp_res.record["label_supplied"] is False

    infer_res = sliding_window_infer_v2(model, pp_res.image, config=sw_config, device=device)

    native_nii = restore_label_to_native_nifti(
        infer_res["pred_labels_pp"],
        pp_res.record,
        reference_header=loaded.reference_header,
    )
    # Round-trip through NIfTI bytes (or saved file) to verify serialized geometry
    if save_native_nifti_path is not None:
        save_native_nifti_path = Path(save_native_nifti_path)
        save_native_nifti_path.parent.mkdir(parents=True, exist_ok=True)
        nib.save(native_nii, str(save_native_nifti_path))
        verified_nii = nib.load(str(save_native_nifti_path))
    else:
        verified_nii = nib.Nifti1Image.from_bytes(native_nii.to_bytes())

    native_pred = np.asarray(verified_nii.dataobj)
    validate_raw_labels(native_pred, context=f"{case_id}:native_pred")

    orig_shape = tuple(loaded.images[0].shape)
    orig_aff = loaded.image_affines[0]
    aff_max_diff = float(np.max(np.abs(verified_nii.affine - orig_aff)))
    orig_ax = "".join(aff2axcodes(orig_aff))
    rest_ax = "".join(aff2axcodes(verified_nii.affine))

    if tuple(native_pred.shape) != orig_shape:
        raise RuntimeError(f"[{case_id}] Restored shape {native_pred.shape} != input shape {orig_shape}.")
    if aff_max_diff > 1e-5 or rest_ax != orig_ax:
        raise RuntimeError(
            f"[{case_id}] Restored geometry mismatch: affine diff={aff_max_diff}, axcodes={rest_ax} vs {orig_ax}."
        )

    return {
        "case_id": case_id,
        "image_only_inference": True,
        "preprocessed_image": pp_res.image,
        "preprocessed_foreground_mask": pp_res.foreground_mask,
        "preprocess_record": pp_res.record,
        "pred_labels_pp": infer_res["pred_labels_pp"],
        "pred_labels_native": native_pred.astype(LABEL_DTYPE_V2, copy=False),
        "native_nifti": native_nii,
        "saved_native_nifti_path": str(save_native_nifti_path) if save_native_nifti_path else None,
        "native_geometry_verified": {
            "shape": list(native_pred.shape),
            "matches_input_shape": tuple(native_pred.shape) == orig_shape,
            "axcodes": rest_ax,
            "matches_input_axcodes": rest_ax == orig_ax,
            "affine_max_diff": aff_max_diff,
            "dtype": str(native_pred.dtype),
            "unique_labels": sorted(int(v) for v in np.unique(native_pred).tolist()),
        },
        "sliding_window_stats": {
            "n_windows": infer_res["n_windows"],
            "window_grid": infer_res["window_grid"],
            "min_voxel_coverage": infer_res["min_voxel_coverage"],
            "max_voxel_coverage": infer_res["max_voxel_coverage"],
            "eval_mode_enforced": infer_res["eval_mode_enforced"],
            "blend_mode": infer_res["blend_mode"],
            "overlap": infer_res["overlap"],
            "roi_size": infer_res["roi_size"],
            "runtime_seconds": infer_res["runtime_seconds"],
        },
    }


def score_native_prediction_against_reference_v2(
    pred_labels_native: np.ndarray,
    seg_path: Path,
    *,
    case_id: str,
    patient_id: str,
) -> Dict[str, Any]:
    """
    Load the reference segmentation NIfTI strictly AFTER image-only inference
    and score the restored native-space prediction using ``metrics_v2``.
    """
    ref_nii = nib.load(str(seg_path))
    ref_arr = np.rint(ref_nii.get_fdata(dtype=np.float32)).astype(LABEL_DTYPE_V2)
    spacing = tuple(float(z) for z in ref_nii.header.get_zooms()[:3])
    return evaluate_case_v2(
        pred_labels_native,
        ref_arr,
        case_id=case_id,
        patient_id=patient_id,
        spacing_mm=spacing,
    )
