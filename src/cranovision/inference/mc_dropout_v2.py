"""
CranioVision — Isolated v2 Monte Carlo Dropout Feasibility Inference Path.

Strictly isolated from legacy preprocessing, legacy configuration, and legacy
inference modules. Designed for bounded feasibility inspection ONLY:
  1. Image-only inference — reference labels are NEVER loaded or consulted
     during preprocessing, stochastic passes, or pass aggregation. Never
     selects a "best" stochastic pass using reference annotations.
  2. Activates ONLY dropout layers with strictly nonzero probability
     (``0 < p < 1``) while keeping every normalization layer (``BatchNorm*``,
     ``InstanceNorm*``, ``GroupNorm``, ``LayerNorm``) strictly in ``eval()``
     mode so normalization behavior remains 100% unchanged.
  3. Preserves model weights, buffers, original per-module ``.training`` modes
     (even mixed modes), and the caller's CPU and CUDA RNG state across all
     devices (seeding ONLY the CPU default generator and, when running on CUDA,
     ONLY the single selected CUDA device generator saved/restored by
     ``torch.random.fork_rng(...)``).
  4. Sampling policy (``per_pass_seeded_independent_window_dropout``):
     pass ``t in {0, ..., T-1}`` seeds the CPU default generator and (if on
     CUDA) the selected CUDA device generator deterministically with
     ``base_seed + t`` inside ``torch.random.fork_rng(devices=fork_devices)``;
     within pass ``t``, each overlapping ``128^3`` sliding window draws an
     independent dropout mask under active nonzero-``p`` dropout, blends pass
     logits with Gaussian weights, and converts to 5-class softmax
     probabilities ``P_t``.
  5. Aggregates strictly via mean probabilities ``P_bar = mean_t(P_t)`` and
     ``argmax(P_bar)``, restoring valid 5-class probabilities (summing to 1.0
     at every native voxel), discrete ``uint8`` masks in ``{0..4}``, and
     continuous uncertainty maps (predictive entropy, epistemic mutual
     information / BALD, mean class-probability std, and inter-pass class
     variation ratio) to exact native NIfTI geometry.
  6. Interpretive boundary: predictive entropy measures 5-class predictive
     spread; calibration (over- or under-confidence) and its causes are NOT
     established here. Do NOT interpret ``1 - variation`` (or low entropy / MI)
     as calibrated confidence or claim clinical safety. Do NOT tune dropout
     rates, thresholds, or select a deployment method from a 3-case
     feasibility check. Outer-test patients remain strictly locked.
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

from ..analysis.dataset_audit_viz import (
    BRATS_LABELS,
    _compose_5class_overlay,
    _draw_contours,
    _window_mri_volume,
    select_focus_slice_coords,
)
from ..data.labels_v2 import CLASS_CODES_V2, NUM_CLASSES_V2, validate_raw_labels
from ..data.preprocessing_v2 import (
    DEFAULT_PREPROCESS_CONFIG_V2,
    LABEL_DTYPE_V2,
    MODALITY_ORDER_V2,
    PreprocessConfigV2,
    load_case_v2,
    preprocess_loaded_case,
    resolve_case_paths_v2,
    restore_label_to_native_nifti,
    restore_to_native,
)
from ..training.losses_v2 import logits_to_probabilities_v2
from ..training.metrics_v2 import AUXILIARY_REGIONS_V2, PRIMARY_REGIONS_V2, evaluate_case_v2
from .sliding_window_v2 import (
    SlidingWindowConfigV2,
    compute_window_starts_1d,
    make_blend_weight_3d,
    sliding_window_infer_v2,
)

MC_DROPOUT_V2_VERSION = "cranovision_mc_dropout_v2.0.0"
MC_SAMPLING_POLICY_V2 = "per_pass_seeded_independent_window_dropout"
PREDETERMINED_FEASIBILITY_CASES_V2: Tuple[str, ...] = (
    "BraTS-GLI-02199-101",
    "BraTS-GLI-02609-102",
    "BraTS-GLI-02609-104",
)

_DROPOUT_TYPES = (
    nn.Dropout,
    nn.Dropout1d,
    nn.Dropout2d,
    nn.Dropout3d,
    nn.AlphaDropout,
    nn.FeatureAlphaDropout,
)
_NORM_TYPES = (
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.SyncBatchNorm,
    nn.InstanceNorm1d,
    nn.InstanceNorm2d,
    nn.InstanceNorm3d,
    nn.GroupNorm,
    nn.LayerNorm,
)


@dataclass(frozen=True)
class MCDropoutConfigV2:
    """Explicit configuration for bounded v2 MC-dropout feasibility inference."""

    n_passes: int = 5
    base_seed: int = 20260401
    sw_config: SlidingWindowConfigV2 = SlidingWindowConfigV2(
        roi_size=(128, 128, 128),
        overlap=0.5,
        blend_mode="gaussian",
        sw_batch_size=1,
        use_amp=True,
    )
    sampling_policy: str = MC_SAMPLING_POLICY_V2
    entropy_eps: float = 1e-7

    def __post_init__(self) -> None:
        if int(self.n_passes) < 2:
            raise ValueError(f"MC dropout requires n_passes >= 2 to measure stochastic variation, got {self.n_passes}.")
        if self.sampling_policy != MC_SAMPLING_POLICY_V2:
            raise ValueError(
                f"Unsupported sampling_policy={self.sampling_policy!r}; expected {MC_SAMPLING_POLICY_V2!r}."
            )
        if float(self.entropy_eps) <= 0.0:
            raise ValueError(f"entropy_eps must be > 0, got {self.entropy_eps}.")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mc_dropout_version": MC_DROPOUT_V2_VERSION,
            "n_passes": int(self.n_passes),
            "base_seed": int(self.base_seed),
            "sampling_policy": self.sampling_policy,
            "sampling_policy_description": (
                "For pass t in 0..n_passes-1, ONLY the CPU default generator and (when running "
                "on CUDA) ONLY the single selected CUDA device generator are seeded deterministically "
                "with base_seed + t inside torch.random.fork_rng(devices=fork_devices), preserving "
                "caller CPU RNG and every CUDA device's RNG state without touching unselected GPUs. "
                "Within pass t, all overlapping 128^3 sliding windows execute in fixed (x,y,z) "
                "order with active nonzero-p dropout drawing fresh independent Bernoulli masks "
                "per window forward pass while all normalization layers remain in eval() mode. "
                "Blended pass logits convert to 5-class softmax probabilities P_t, aggregated "
                "strictly as mean_t(P_t) without consulting reference labels."
            ),
            "entropy_eps": float(self.entropy_eps),
            "sw_config": self.sw_config.to_dict(),
            "calibration_and_safety_disclaimer": (
                "Uncertainty/variation summaries (predictive entropy, epistemic mutual information, "
                "class-probability std, variation ratio) are raw predictive-spread and stochastic-pass "
                "dispersion diagnostics. Predictive entropy measures class-probability spread; calibration "
                "(over- or under-confidence) and its causes are not established here. Do NOT interpret "
                "1 - variation or low entropy as calibrated confidence or claim clinical safety."
            ),
        }


def inspect_dropout_and_norm_modules_v2(model: nn.Module) -> Dict[str, Any]:
    """Inventory all dropout modules (separating p > 0 vs p == 0) and normalization modules."""
    active_dropout: List[Dict[str, Any]] = []
    zero_p_dropout: List[Dict[str, Any]] = []
    norm_modules: List[Dict[str, Any]] = []

    for name, mod in model.named_modules():
        if isinstance(mod, _DROPOUT_TYPES):
            p = float(getattr(mod, "p", 0.0))
            entry = {"name": name, "type": type(mod).__name__, "p": p, "training": bool(mod.training)}
            if 0.0 < p < 1.0:
                active_dropout.append(entry)
            else:
                zero_p_dropout.append(entry)
        elif isinstance(mod, _NORM_TYPES):
            norm_modules.append(
                {
                    "name": name,
                    "type": type(mod).__name__,
                    "training": bool(mod.training),
                    "track_running_stats": getattr(mod, "track_running_stats", None),
                }
            )

    return {
        "n_nonzero_p_dropout": len(active_dropout),
        "n_zero_p_dropout": len(zero_p_dropout),
        "n_norm_layers": len(norm_modules),
        "nonzero_p_dropout_layers": active_dropout,
        "zero_p_dropout_layers": zero_p_dropout,
        "norm_layers": norm_modules,
    }


def _seed_scoped_generators_v2(seed: int, *, cuda_device_index: Optional[int]) -> None:
    """
    Seed ONLY the CPU default generator and, if ``cuda_device_index`` is not None,
    ONLY that single CUDA device's default generator.

    Deliberately avoids ``torch.manual_seed`` and ``torch.cuda.manual_seed_all``,
    both of which mutate RNG state on every CUDA device (including devices not
    snapshotted by ``torch.random.fork_rng(devices=fork_devices)``).
    """
    seed_int = int(seed)
    torch.default_generator.manual_seed(seed_int)
    if cuda_device_index is not None:
        torch.cuda.init()
        torch.cuda.default_generators[int(cuda_device_index)].manual_seed(seed_int)


def _run_one_sliding_window_pass_v2(
    model: nn.Module,
    vol: torch.Tensor,
    *,
    windows: Sequence[Tuple[int, int, int]],
    roi: Tuple[int, int, int],
    work_spatial: Tuple[int, int, int],
    orig_spatial: Tuple[int, int, int],
    pad_before: Sequence[int],
    blend_w: torch.Tensor,
    sw_batch_size: int,
    device: torch.device,
    use_amp_eff: bool,
) -> torch.Tensor:
    """Execute one sliding-window pass with the model's current module modes; return (1, 5, D, H, W) probabilities on CPU."""
    acc_logits = torch.zeros((1, NUM_CLASSES_V2, *work_spatial), dtype=torch.float32, device=device)
    acc_weights = torch.zeros((1, 1, *work_spatial), dtype=torch.float32, device=device)

    for i in range(0, len(windows), sw_batch_size):
        chunk = windows[i : i + sw_batch_size]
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
                f"Model output shape {tuple(out_f.shape)} != expected ({len(chunk)}, {NUM_CLASSES_V2}, {roi[0]}, {roi[1]}, {roi[2]})."
            )
        for b_idx, (sx, sy, sz) in enumerate(chunk):
            acc_logits[:, :, sx : sx + roi[0], sy : sy + roi[1], sz : sz + roi[2]] += (
                out_f[b_idx : b_idx + 1] * blend_w
            )
            acc_weights[:, :, sx : sx + roi[0], sy : sy + roi[1], sz : sz + roi[2]] += blend_w

    blended_logits = (acc_logits / acc_weights).cpu()
    blended_logits = blended_logits[
        :,
        :,
        pad_before[0] : pad_before[0] + orig_spatial[0],
        pad_before[1] : pad_before[1] + orig_spatial[1],
        pad_before[2] : pad_before[2] + orig_spatial[2],
    ]
    if not torch.isfinite(blended_logits).all():
        raise RuntimeError("Non-finite logits produced during MC-dropout sliding-window pass.")
    return logits_to_probabilities_v2(blended_logits)


def mc_dropout_sliding_window_infer_v2(
    model: nn.Module,
    image: Any,
    *,
    config: MCDropoutConfigV2 = MCDropoutConfigV2(),
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Run bounded image-only 5-class 3D MC-dropout sliding-window inference on a
    preprocessed MRI volume ``(4, D, H, W)`` or ``(1, 4, D, H, W)``.

    Guarantees:
      - Activates ONLY dropout modules with ``0 < p < 1``; keeps all
        normalization modules strictly in ``eval()`` mode.
      - Raises ``ValueError`` if no nonzero-``p`` dropout module exists.
      - Restores every submodule's exact original ``.training`` mode in
        ``finally:`` and leaves model weights, buffers, and caller RNG untouched.
      - Computes online mean probabilities, per-class std across passes,
        predictive entropy ``H(P_bar)``, epistemic mutual information
        ``H(P_bar) - mean_t(H(P_t))``, and inter-pass class variation ratio
        without storing all ``T`` full 5-class probability volumes in RAM.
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
        raise ValueError("Input image to mc_dropout_sliding_window_infer_v2 contains non-finite values.")

    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
    sw_cfg = config.sw_config
    use_amp_eff = bool(sw_cfg.use_amp and device.type == "cuda")

    # Verify nonzero-p dropout layers exist BEFORE modifying any mode
    inv_before = inspect_dropout_and_norm_modules_v2(model)
    if inv_before["n_nonzero_p_dropout"] < 1:
        raise ValueError(
            "Model has 0 dropout layers with nonzero probability (0 < p < 1); "
            "cannot run MC-dropout stochastic inference."
        )

    orig_spatial = tuple(int(s) for s in arr.shape[2:])
    roi = tuple(int(s) for s in sw_cfg.roi_size)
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
        vol = torch.nn.functional.pad(arr, pad_arg, mode="constant", value=0.0)
    else:
        vol = arr

    work_spatial = tuple(int(s) for s in vol.shape[2:])
    starts_x = compute_window_starts_1d(work_spatial[0], roi[0], sw_cfg.overlap)
    starts_y = compute_window_starts_1d(work_spatial[1], roi[1], sw_cfg.overlap)
    starts_z = compute_window_starts_1d(work_spatial[2], roi[2], sw_cfg.overlap)
    windows: List[Tuple[int, int, int]] = [
        (sx, sy, sz) for sx in starts_x for sy in starts_y for sz in starts_z
    ]
    blend_w = make_blend_weight_3d(
        roi, blend_mode=sw_cfg.blend_mode, sigma_scale=sw_cfg.sigma_scale, device=device
    )

    # Snapshot exact original per-module .training flags so mixed modes restore cleanly
    orig_modes: Dict[str, bool] = {name: bool(mod.training) for name, mod in model.named_modules()}

    # Put entire model into eval(), then activate ONLY nonzero-p dropout layers
    model.eval()
    activated_dropout_names: List[str] = []
    for name, mod in model.named_modules():
        if isinstance(mod, _DROPOUT_TYPES):
            p = float(getattr(mod, "p", 0.0))
            if 0.0 < p < 1.0:
                mod.train(True)
                activated_dropout_names.append(name)

    # Verify invariant during stochastic inference: ALL norm layers eval(), ONLY nonzero-p dropout train()
    all_norms_eval = all(
        (not mod.training) for mod in model.modules() if isinstance(mod, _NORM_TYPES)
    )
    all_nonzero_dropout_active = all(
        mod.training
        for mod in model.modules()
        if isinstance(mod, _DROPOUT_TYPES) and (0.0 < float(getattr(mod, "p", 0.0)) < 1.0)
    )
    all_zero_p_dropout_eval = all(
        (not mod.training)
        for mod in model.modules()
        if isinstance(mod, _DROPOUT_TYPES) and not (0.0 < float(getattr(mod, "p", 0.0)) < 1.0)
    )

    T = int(config.n_passes)
    eps = float(config.entropy_eps)
    sum_probs = np.zeros((NUM_CLASSES_V2, *orig_spatial), dtype=np.float64)
    sum_probs_sq = np.zeros((NUM_CLASSES_V2, *orig_spatial), dtype=np.float64)
    sum_pass_entropy = np.zeros(orig_spatial, dtype=np.float64)
    vote_counts = np.zeros((NUM_CLASSES_V2, *orig_spatial), dtype=np.uint16)

    pass_seeds: List[int] = []
    pass_seconds: List[float] = []
    pass_fg_voxels: List[int] = []

    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"CUDA device {device} requested for MC-dropout inference, but CUDA is not available."
            )
        cuda_device_index: Optional[int] = (
            int(device.index) if device.index is not None else int(torch.cuda.current_device())
        )
        fork_devices: List[int] = [cuda_device_index]
        torch.cuda.reset_peak_memory_stats(cuda_device_index)
    else:
        cuda_device_index = None
        fork_devices = []

    try:
        if not (all_norms_eval and all_nonzero_dropout_active and all_zero_p_dropout_eval):
            raise RuntimeError(
                f"Module mode invariant failed before MC passes: norms_eval={all_norms_eval}, "
                f"nonzero_dropout_active={all_nonzero_dropout_active}, zero_p_dropout_eval={all_zero_p_dropout_eval}."
            )
        with torch.no_grad():
            with torch.random.fork_rng(devices=fork_devices, enabled=True):
                for t in range(T):
                    tp0 = time.perf_counter()
                    p_seed = int(config.base_seed) + t
                    pass_seeds.append(p_seed)
                    _seed_scoped_generators_v2(p_seed, cuda_device_index=cuda_device_index)

                    probs_t_tensor = _run_one_sliding_window_pass_v2(
                        model,
                        vol,
                        windows=windows,
                        roi=roi,
                        work_spatial=work_spatial,
                        orig_spatial=orig_spatial,
                        pad_before=pad_before,
                        blend_w=blend_w,
                        sw_batch_size=sw_cfg.sw_batch_size,
                        device=device,
                        use_amp_eff=use_amp_eff,
                    )
                    probs_t = probs_t_tensor[0].numpy().astype(np.float64)  # (5, D, H, W)
                    sum_probs += probs_t
                    sum_probs_sq += probs_t * probs_t
                    ent_t = -np.sum(probs_t * np.log(np.clip(probs_t, eps, 1.0)), axis=0)
                    sum_pass_entropy += ent_t

                    pred_t = np.argmax(probs_t, axis=0).astype(np.uint8)
                    pass_fg_voxels.append(int(np.count_nonzero(pred_t > 0)))
                    for cls_id in range(NUM_CLASSES_V2):
                        vote_counts[cls_id] += (pred_t == cls_id).astype(np.uint16)

                    pass_seconds.append(round(time.perf_counter() - tp0, 3))
    finally:
        # Restore exact original per-module training modes
        for name, mod in model.named_modules():
            mod.train(orig_modes[name])

    peak_alloc_mb = (
        round(torch.cuda.max_memory_allocated(cuda_device_index) / (1024 ** 2), 2)
        if cuda_device_index is not None
        else 0.0
    )
    peak_res_mb = (
        round(torch.cuda.max_memory_reserved(cuda_device_index) / (1024 ** 2), 2)
        if cuda_device_index is not None
        else 0.0
    )

    mean_probs = (sum_probs / float(T)).astype(np.float32)
    # Renormalize strictly for floating-point simplex precision
    prob_sum = np.sum(mean_probs, axis=0, keepdims=True)
    mean_probs = np.divide(mean_probs, np.maximum(prob_sum, 1e-12)).astype(np.float32)

    var_probs = np.maximum((sum_probs_sq / float(T)) - (mean_probs.astype(np.float64) ** 2), 0.0)
    mean_prob_std = np.mean(np.sqrt(var_probs), axis=0).astype(np.float32)

    pred_entropy = (-np.sum(mean_probs.astype(np.float64) * np.log(np.clip(mean_probs.astype(np.float64), eps, 1.0)), axis=0)).astype(np.float32)
    expected_entropy = (sum_pass_entropy / float(T)).astype(np.float32)
    mutual_info = np.maximum(pred_entropy - expected_entropy, 0.0).astype(np.float32)

    max_votes = np.max(vote_counts, axis=0).astype(np.float32)
    variation_ratio = (1.0 - max_votes / float(T)).astype(np.float32)

    pred_labels_pp = np.argmax(mean_probs, axis=0).astype(LABEL_DTYPE_V2)[None]  # (1, D, H, W)
    validate_raw_labels(pred_labels_pp, context="mc_dropout_sliding_window_infer_v2")

    return {
        "mc_dropout_version": MC_DROPOUT_V2_VERSION,
        "sampling_policy": config.sampling_policy,
        "n_passes": T,
        "pass_seeds": pass_seeds,
        "pass_seconds": pass_seconds,
        "pass_fg_voxels": pass_fg_voxels,
        "n_windows_per_pass": len(windows),
        "window_grid": [len(starts_x), len(starts_y), len(starts_z)],
        "n_active_nonzero_dropout_layers": len(activated_dropout_names),
        "active_dropout_layer_names": activated_dropout_names,
        "all_norm_layers_kept_eval": bool(all_norms_eval),
        "all_zero_p_dropout_kept_eval": bool(all_zero_p_dropout_eval),
        "mean_probabilities_pp": mean_probs,       # (5, D, H, W) float32
        "pred_labels_pp": pred_labels_pp,          # (1, D, H, W) uint8
        "predictive_entropy_pp": pred_entropy,     # (D, H, W) float32 (nats)
        "mutual_information_pp": mutual_info,      # (D, H, W) float32 (nats)
        "mean_prob_std_pp": mean_prob_std,         # (D, H, W) float32
        "variation_ratio_pp": variation_ratio,     # (D, H, W) float32 in [0, 1 - 1/T]
        "unique_pred_labels": sorted(int(v) for v in np.unique(pred_labels_pp).tolist()),
        "n_disagreement_voxels_pp": int(np.count_nonzero(variation_ratio > 0.0)),
        "peak_allocated_mb": peak_alloc_mb,
        "peak_reserved_mb": peak_res_mb,
        "runtime_seconds": round(time.perf_counter() - t0, 3),
    }


def _restore_probabilities_to_native_v2(
    probs_pp: np.ndarray,
    record: Mapping[str, Any],
) -> np.ndarray:
    """
    Restore ``(5, D, H, W)`` probabilities to exact native NIfTI geometry,
    enforcing a valid 5-class probability simplex everywhere (voxels outside
    the foreground crop box receive ``p[0] = 1.0, p[1:] = 0.0``).
    """
    probs_native = restore_to_native(probs_pp, record, is_label=False)
    # Identify outside-crop voxels where restored sum is 0.0 -> assign BG=1.0
    s = np.sum(probs_native, axis=0)
    outside = s < 1e-6
    if np.any(outside):
        probs_native[:, outside] = 0.0
        probs_native[0, outside] = 1.0
    # Renormalize strictly so every voxel sums to 1.0 in [0, 1]
    probs_native = np.clip(probs_native, 0.0, 1.0)
    s_new = np.sum(probs_native, axis=0, keepdims=True)
    probs_native = np.divide(probs_native, np.maximum(s_new, 1e-12)).astype(np.float32)
    return probs_native


def predict_case_mc_dropout_to_native_v2(
    model: nn.Module,
    case_paths: Mapping[str, Optional[Path]],
    *,
    case_id: str,
    mc_config: MCDropoutConfigV2 = MCDropoutConfigV2(),
    preprocess_config: PreprocessConfigV2 = DEFAULT_PREPROCESS_CONFIG_V2,
    device: Optional[torch.device] = None,
    save_output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Full image-only MC-dropout inference for one case (reference labels NEVER
    loaded during inference), restoring:
      - ``mc_mean_pred_native`` (``uint8`` in ``{0..4}``, exact native geometry)
      - ``mean_probabilities_native`` (``(5, X, Y, Z)`` ``float32``, sums to 1.0)
      - ``predictive_entropy_native`` (``(X, Y, Z)`` ``float32``)
      - ``mutual_information_native`` (``(X, Y, Z)`` ``float32``)
      - ``mean_prob_std_native`` (``(X, Y, Z)`` ``float32``)
      - ``variation_ratio_native`` (``(X, Y, Z)`` ``float32``)
    """
    loaded = load_case_v2(
        case_paths,
        case_id=case_id,
        include_label=False,
        modality_order=preprocess_config.modality_order,
    )
    assert loaded.label is None, "Image-only MC-dropout inference must never load reference labels."
    pp_res = preprocess_loaded_case(loaded, include_label=False, config=preprocess_config)
    assert pp_res.label is None and pp_res.record["label_supplied"] is False

    mc_res = mc_dropout_sliding_window_infer_v2(model, pp_res.image, config=mc_config, device=device)

    native_pred_nii = restore_label_to_native_nifti(
        mc_res["pred_labels_pp"],
        pp_res.record,
        reference_header=loaded.reference_header,
    )
    mean_probs_native = _restore_probabilities_to_native_v2(mc_res["mean_probabilities_pp"], pp_res.record)
    entropy_native = np.maximum(restore_to_native(mc_res["predictive_entropy_pp"], pp_res.record, is_label=False), 0.0).astype(np.float32)
    mi_native = np.maximum(restore_to_native(mc_res["mutual_information_pp"], pp_res.record, is_label=False), 0.0).astype(np.float32)
    std_native = np.maximum(restore_to_native(mc_res["mean_prob_std_pp"], pp_res.record, is_label=False), 0.0).astype(np.float32)
    var_ratio_native = np.clip(restore_to_native(mc_res["variation_ratio_pp"], pp_res.record, is_label=False), 0.0, 1.0).astype(np.float32)

    orig_shape = tuple(loaded.images[0].shape)
    orig_aff = loaded.image_affines[0]
    orig_ax = "".join(aff2axcodes(orig_aff))

    saved_paths: Dict[str, str] = {}
    if save_output_dir is not None:
        save_output_dir = Path(save_output_dir)
        save_output_dir.mkdir(parents=True, exist_ok=True)
        pred_p = save_output_dir / f"{case_id}_mc_mean_pred_native.nii.gz"
        ent_p = save_output_dir / f"{case_id}_mc_predictive_entropy_native.nii.gz"
        mi_p = save_output_dir / f"{case_id}_mc_mutual_info_native.nii.gz"
        vr_p = save_output_dir / f"{case_id}_mc_variation_ratio_native.nii.gz"
        nib.save(native_pred_nii, str(pred_p))
        nib.save(nib.Nifti1Image(entropy_native, orig_aff), str(ent_p))
        nib.save(nib.Nifti1Image(mi_native, orig_aff), str(mi_p))
        nib.save(nib.Nifti1Image(var_ratio_native, orig_aff), str(vr_p))
        verified_nii = nib.load(str(pred_p))
        saved_paths = {
            "mc_mean_pred_nifti": str(pred_p),
            "predictive_entropy_nifti": str(ent_p),
            "mutual_information_nifti": str(mi_p),
            "variation_ratio_nifti": str(vr_p),
        }
    else:
        verified_nii = nib.Nifti1Image.from_bytes(native_pred_nii.to_bytes())

    native_pred = np.asarray(verified_nii.dataobj).astype(LABEL_DTYPE_V2)
    validate_raw_labels(native_pred, context=f"{case_id}:mc_native_pred")

    aff_max_diff = float(np.max(np.abs(verified_nii.affine - orig_aff)))
    rest_ax = "".join(aff2axcodes(verified_nii.affine))
    if tuple(native_pred.shape) != orig_shape or tuple(mean_probs_native.shape) != (NUM_CLASSES_V2, *orig_shape):
        raise RuntimeError(
            f"[{case_id}] Native shape mismatch: pred={native_pred.shape}, probs={mean_probs_native.shape}, orig={orig_shape}."
        )
    if aff_max_diff > 1e-5 or rest_ax != orig_ax:
        raise RuntimeError(f"[{case_id}] Restored geometry mismatch: affine diff={aff_max_diff}, axcodes={rest_ax} vs {orig_ax}.")

    return {
        "case_id": case_id,
        "native_shape": list(orig_shape),
        "spacing_mm": [float(s) for s in loaded.reference_header.get_zooms()[:3]],
        "axcodes": rest_ax,
        "affine": orig_aff,
        "affine_max_diff": aff_max_diff,
        "mc_mean_pred_native": native_pred,
        "mean_probabilities_native": mean_probs_native,
        "predictive_entropy_native": entropy_native,
        "mutual_information_native": mi_native,
        "mean_prob_std_native": std_native,
        "variation_ratio_native": var_ratio_native,
        "saved_paths": saved_paths,
        "mc_inference_meta": {
            k: v
            for k, v in mc_res.items()
            if k not in (
                "mean_probabilities_pp",
                "pred_labels_pp",
                "predictive_entropy_pp",
                "mutual_information_pp",
                "mean_prob_std_pp",
                "variation_ratio_pp",
            )
        },
    }


def _compute_confusion_5x5_v2(ref: np.ndarray, pred: np.ndarray) -> List[List[int]]:
    r = ref.ravel().astype(np.int64)
    p = pred.ravel().astype(np.int64)
    cm = np.bincount(r * NUM_CLASSES_V2 + p, minlength=NUM_CLASSES_V2 * NUM_CLASSES_V2)
    return cm.reshape((NUM_CLASSES_V2, NUM_CLASSES_V2)).tolist()


def evaluate_deterministic_vs_mc_case_v2(
    *,
    model: nn.Module,
    case_dir: Path,
    case_id: str,
    mc_config: MCDropoutConfigV2 = MCDropoutConfigV2(),
    preprocess_config: PreprocessConfigV2 = DEFAULT_PREPROCESS_CONFIG_V2,
    device: Optional[torch.device] = None,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Compare ordinary deterministic inference (1 pass, dropout eval) against
    MC-dropout argmax-of-mean-probabilities (``T`` stochastic passes) on one
    inner-validation case. Reference labels are loaded strictly AFTER both
    image-only inference passes complete.
    """
    case_paths = resolve_case_paths_v2(case_dir, case_id, require_label=True)
    # 1. Image-only preprocessing shared identically between deterministic & MC
    loaded_img = load_case_v2(
        case_paths,
        case_id=case_id,
        include_label=False,
        modality_order=preprocess_config.modality_order,
    )
    pp_img = preprocess_loaded_case(loaded_img, include_label=False, config=preprocess_config)
    orig_aff = loaded_img.image_affines[0]
    spacing_mm = tuple(float(s) for s in loaded_img.reference_header.get_zooms()[:3])
    axcodes = "".join(aff2axcodes(orig_aff))

    # 2. Ordinary deterministic inference (1 pass, eval() mode)
    det_res = sliding_window_infer_v2(model, pp_img.image, config=mc_config.sw_config, device=device)
    det_nii = restore_label_to_native_nifti(
        det_res["pred_labels_pp"],
        pp_img.record,
        reference_header=loaded_img.reference_header,
    )
    det_pred_native = np.asarray(det_nii.dataobj).astype(LABEL_DTYPE_V2)

    # 3. Bounded MC-dropout inference (T passes, only nonzero-p dropout active)
    mc_out = predict_case_mc_dropout_to_native_v2(
        model,
        case_paths,
        case_id=case_id,
        mc_config=mc_config,
        preprocess_config=preprocess_config,
        device=device,
        save_output_dir=(Path(output_dir) / "nifti") if output_dir is not None else None,
    )
    mc_pred_native = mc_out["mc_mean_pred_native"]

    if output_dir is not None:
        det_p = Path(output_dir) / "nifti" / f"{case_id}_det_pred_native.nii.gz"
        det_p.parent.mkdir(parents=True, exist_ok=True)
        nib.save(det_nii, str(det_p))
        mc_out["saved_paths"]["det_pred_nifti"] = str(det_p)

    # 4. Load reference labels ONLY AFTER inference for evaluation
    ref_nii = nib.load(str(case_paths["seg"]))
    ref_native = np.rint(np.asarray(ref_nii.dataobj)).astype(LABEL_DTYPE_V2)
    validate_raw_labels(ref_native, context=f"{case_id}:ref")

    det_score = evaluate_case_v2(
        det_pred_native, ref_native, spacing_mm=spacing_mm, case_id=case_id, patient_id=case_id.rsplit("-", 1)[0]
    )
    mc_score = evaluate_case_v2(
        mc_pred_native, ref_native, spacing_mm=spacing_mm, case_id=case_id, patient_id=case_id.rsplit("-", 1)[0]
    )
    det_regions = {**det_score["primary_regions"], **det_score["auxiliary_regions"]}
    mc_regions = {**mc_score["primary_regions"], **mc_score["auxiliary_regions"]}
    det_cm = _compute_confusion_5x5_v2(ref_native, det_pred_native)
    mc_cm = _compute_confusion_5x5_v2(ref_native, mc_pred_native)

    # Operational all-four-zero MRI mask (NOT a clinically verified brain mask)
    zero4_mask = (
        (loaded_img.images[0] == 0)
        & (loaded_img.images[1] == 0)
        & (loaded_img.images[2] == 0)
        & (loaded_img.images[3] == 0)
    )
    det_zero4_vox = int(np.count_nonzero((det_pred_native > 0) & zero4_mask))
    mc_zero4_vox = int(np.count_nonzero((mc_pred_native > 0) & zero4_mask))

    # Voxelwise disagreement & uncertainty summaries
    n_det_vs_mc_changed = int(np.count_nonzero(det_pred_native != mc_pred_native))
    fg_union = (ref_native > 0) | (det_pred_native > 0) | (mc_pred_native > 0)
    ent = mc_out["predictive_entropy_native"]
    mi = mc_out["mutual_information_native"]
    vr = mc_out["variation_ratio_native"]
    std_m = mc_out["mean_prob_std_native"]

    per_region_comp: Dict[str, Any] = {}
    for rname in PRIMARY_REGIONS_V2 + AUXILIARY_REGIONS_V2:
        dr = det_regions[rname]
        mr = mc_regions[rname]
        per_region_comp[rname] = {
            "ref_voxels": int(dr["ref_voxels"]),
            "det_pred_voxels": int(dr["pred_voxels"]),
            "mc_pred_voxels": int(mr["pred_voxels"]),
            "det_dice": round(float(dr["dice"]), 6),
            "mc_dice": round(float(mr["dice"]), 6),
            "delta_mc_minus_det": round(float(mr["dice"]) - float(dr["dice"]), 6),
            "det_empty_ref_fp_voxels": int(dr["pred_voxels"]) if int(dr["ref_voxels"]) == 0 else 0,
            "mc_empty_ref_fp_voxels": int(mr["pred_voxels"]) if int(mr["ref_voxels"]) == 0 else 0,
        }

    netc_ref_v = int(det_regions["NETC"]["ref_voxels"])
    netc_comp = {
        "ref_voxels": netc_ref_v,
        "det_pred_voxels": int(det_regions["NETC"]["pred_voxels"]),
        "mc_pred_voxels": int(mc_regions["NETC"]["pred_voxels"]),
        "det_overlap_tp_voxels": int(det_cm[1][1]),
        "mc_overlap_tp_voxels": int(mc_cm[1][1]),
        "det_dice": round(float(det_regions["NETC"]["dice"]), 6),
        "mc_dice": round(float(mc_regions["NETC"]["dice"]), 6),
    }

    summary = {
        "case_id": case_id,
        "patient_id": case_id.rsplit("-", 1)[0],
        "native_shape": list(ref_native.shape),
        "spacing_mm": list(spacing_mm),
        "axcodes": axcodes,
        "primary_macro_4": {
            "det_dice_all": round(float(det_score["primary_macro_4"]["dice_all"]), 6),
            "mc_dice_all": round(float(mc_score["primary_macro_4"]["dice_all"]), 6),
            "delta_dice_all": round(
                float(mc_score["primary_macro_4"]["dice_all"]) - float(det_score["primary_macro_4"]["dice_all"]), 6
            ),
            "det_dice_present_ref": round(float(det_score["primary_macro_4"]["dice_present_ref"]), 6),
            "mc_dice_present_ref": round(float(mc_score["primary_macro_4"]["dice_present_ref"]), 6),
            "delta_dice_present_ref": round(
                float(mc_score["primary_macro_4"]["dice_present_ref"]) - float(det_score["primary_macro_4"]["dice_present_ref"]), 6
            ),
        },
        "per_region": per_region_comp,
        "netc_overlap": netc_comp,
        "false_positive_volumes": {
            "ET_empty_ref_fp_det": per_region_comp["ET"]["det_empty_ref_fp_voxels"],
            "ET_empty_ref_fp_mc": per_region_comp["ET"]["mc_empty_ref_fp_voxels"],
            "RC_empty_ref_fp_det": per_region_comp["RC"]["det_empty_ref_fp_voxels"],
            "RC_empty_ref_fp_mc": per_region_comp["RC"]["mc_empty_ref_fp_voxels"],
            "NETC_empty_ref_fp_det": per_region_comp["NETC"]["det_empty_ref_fp_voxels"],
            "NETC_empty_ref_fp_mc": per_region_comp["NETC"]["mc_empty_ref_fp_voxels"],
            "all_four_zero_mri_fg_det": det_zero4_vox,
            "all_four_zero_mri_fg_mc": mc_zero4_vox,
        },
        "stochastic_dispersion": {
            "n_voxels_det_vs_mc_changed": n_det_vs_mc_changed,
            "n_voxels_inter_pass_disagreement": int(np.count_nonzero(vr > 0.0)),
            "mean_entropy_fg_union_nats": round(float(np.mean(ent[fg_union])) if np.any(fg_union) else 0.0, 5),
            "max_entropy_nats": round(float(np.max(ent)), 5),
            "mean_mutual_info_fg_union_nats": round(float(np.mean(mi[fg_union])) if np.any(fg_union) else 0.0, 5),
            "max_mutual_info_nats": round(float(np.max(mi)), 5),
            "mean_prob_std_fg_union": round(float(np.mean(std_m[fg_union])) if np.any(fg_union) else 0.0, 5),
            "max_variation_ratio": round(float(np.max(vr)), 4),
            "pass_fg_voxels": mc_out["mc_inference_meta"]["pass_fg_voxels"],
            "disclaimer": "Raw inter-pass stochastic dispersion only — NOT calibrated confidence or clinical safety.",
        },
        "runtime": {
            "det_seconds": float(det_res["runtime_seconds"]),
            "mc_total_seconds": float(mc_out["mc_inference_meta"]["runtime_seconds"]),
            "mc_per_pass_seconds": mc_out["mc_inference_meta"]["pass_seconds"],
            "mc_over_det_ratio": round(
                float(mc_out["mc_inference_meta"]["runtime_seconds"]) / max(float(det_res["runtime_seconds"]), 1e-6), 2
            ),
            "mc_peak_allocated_mb": mc_out["mc_inference_meta"]["peak_allocated_mb"],
            "mc_peak_reserved_mb": mc_out["mc_inference_meta"]["peak_reserved_mb"],
        },
        "saved_paths": mc_out["saved_paths"],
    }

    return {
        "summary": summary,
        "arrays": {
            "t1c": loaded_img.images[1],
            "ref": ref_native,
            "det_pred": det_pred_native,
            "mc_pred": mc_pred_native,
            "predictive_entropy": ent,
            "mutual_information": mi,
            "variation_ratio": vr,
        },
    }


def plot_mc_dropout_case_panels_v2(
    *,
    t1c_3d: np.ndarray,
    ref_3d: np.ndarray,
    det_pred_3d: np.ndarray,
    mc_pred_3d: np.ndarray,
    entropy_3d: np.ndarray,
    mi_3d: np.ndarray,
    var_ratio_3d: np.ndarray,
    case_summary: Mapping[str, Any],
    output_primary_path: Path,
    output_uncertainty_path: Path,
    focus_label: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Render two clean, non-overlapping matched native-space triplanar figures:
      1. Primary 4-row comparison: Reference, Deterministic M3C, MC-Mean (T=5),
         and Predictive Entropy H(P_bar) heatmap over T1c.
      2. Epistemic uncertainty breakdown (2-row): Mutual Information (BALD) and
         Inter-Pass Class Variation Ratio (explicitly labeled NOT calibrated confidence).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    bg = _window_mri_volume(t1c_3d)
    eff_focus = focus_label if (focus_label is not None and np.any(ref_3d == int(focus_label))) else None
    x, y, z = select_focus_slice_coords(ref_3d, focus_label=eff_focus)

    cid = str(case_summary["case_id"])
    pid = str(case_summary["patient_id"])
    shape_use = case_summary["native_shape"]
    sp = case_summary["spacing_mm"]
    axc = case_summary["axcodes"]
    pm4 = case_summary["primary_macro_4"]
    fp = case_summary["false_positive_volumes"]
    sd = case_summary["stochastic_dispersion"]

    vnames = (f"Axial (z={z})", f"Coronal (y={y})", f"Sagittal (x={x})")
    views_bg = [bg[:, :, z].T, bg[:, y, :].T, bg[x, :, :].T]
    views_ref = [ref_3d[:, :, z].T, ref_3d[:, y, :].T, ref_3d[x, :, :].T]
    views_det = [det_pred_3d[:, :, z].T, det_pred_3d[:, y, :].T, det_pred_3d[x, :, :].T]
    views_mc = [mc_pred_3d[:, :, z].T, mc_pred_3d[:, y, :].T, mc_pred_3d[x, :, :].T]
    views_ent = [entropy_3d[:, :, z].T, entropy_3d[:, y, :].T, entropy_3d[x, :, :].T]
    views_mi = [mi_3d[:, :, z].T, mi_3d[:, y, :].T, mi_3d[x, :, :].T]
    views_vr = [var_ratio_3d[:, :, z].T, var_ratio_3d[:, y, :].T, var_ratio_3d[x, :, :].T]

    # --- Figure 1: 4-row primary comparison (Ref, Det, MC-Mean, Predictive Entropy) ---
    fig, axes = plt.subplots(4, 3, figsize=(15.2, 18.2), dpi=160, facecolor="#0F172A")
    fig.subplots_adjust(left=0.035, right=0.905, top=0.885, bottom=0.068, wspace=0.06, hspace=0.29)

    seg_rows = (
        ("ROW 1: REFERENCE ANNOTATION (*-seg.nii)", views_ref, "#38BDF8"),
        (
            f"ROW 2: DETERMINISTIC M3C (1 PASS, DROPOUT OFF)  |  Macro4={pm4['det_dice_all']:.3f} | Zero4={fp['all_four_zero_mri_fg_det']:,}",
            views_det,
            "#FB7185",
        ),
        (
            f"ROW 3: MC-MEAN ARGMAX (T=5 PASSES, DROPOUT ON)  |  Macro4={pm4['mc_dice_all']:.3f} ({pm4['delta_dice_all']:+.3f}) | Zero4={fp['all_four_zero_mri_fg_mc']:,}",
            views_mc,
            "#34D399",
        ),
    )
    for r, (rlabel, masks, rcol) in enumerate(seg_rows):
        for c in range(3):
            ax = axes[r, c]
            ax.set_facecolor("#000000")
            ax.imshow(_compose_5class_overlay(views_bg[c], masks[c], alpha=0.48), origin="lower", interpolation="nearest")
            _draw_contours(ax, masks[c], linewidth=0.85)
            ax.set_xticks([])
            ax.set_yticks([])
            for spn in ax.spines.values():
                spn.set_edgecolor("#475569")
                spn.set_linewidth(0.8)
            ax.set_title(vnames[c], color="#E2E8F0", fontsize=9.2, fontweight="bold", pad=4)
        fig.text(0.47, axes[r, 0].get_position().y1 + 0.015, rlabel, ha="center", va="bottom", color=rcol, fontsize=9.4, fontweight="bold")

    # Row 4: Predictive Entropy heatmap over T1c
    ent_vmax = max(float(np.log(NUM_CLASSES_V2)), 1.0)
    im_ent = None
    for c in range(3):
        ax = axes[3, c]
        ax.set_facecolor("#000000")
        ax.imshow(views_bg[c], cmap="gray", vmin=0.0, vmax=1.0, origin="lower", interpolation="nearest")
        masked_ent = np.ma.masked_where(views_ent[c] < 0.03, views_ent[c])
        im_ent = ax.imshow(masked_ent, cmap="magma", vmin=0.0, vmax=ent_vmax, alpha=0.78, origin="lower", interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for spn in ax.spines.values():
            spn.set_edgecolor("#475569")
            spn.set_linewidth(0.8)
        ax.set_title(vnames[c], color="#E2E8F0", fontsize=9.2, fontweight="bold", pad=4)
    fig.text(
        0.47,
        axes[3, 0].get_position().y1 + 0.015,
        f"ROW 4: PREDICTIVE ENTROPY H(P_bar) [nats, max={sd['max_entropy_nats']:.3f}] — Raw Dispersion (NOT Calibrated Confidence)",
        ha="center",
        va="bottom",
        color="#FBBF24",
        fontsize=9.3,
        fontweight="bold",
    )
    cax = fig.add_axes([0.922, axes[3, 2].get_position().y0, 0.016, axes[3, 2].get_position().height])
    cb = fig.colorbar(im_ent, cax=cax)
    cb.set_label("Entropy (nats)", color="#E2E8F0", fontsize=8.5)
    cb.ax.yaxis.set_tick_params(color="#CBD5E1", labelsize=8.0)
    plt.setp(cb.ax.get_yticklabels(), color="#CBD5E1")

    fig.text(0.47, 0.980, f"MC-Dropout Feasibility Check (M3C best.pt, T=5) — {cid} (Patient {pid})", ha="center", va="top", color="#FFFFFF", fontsize=12.0, fontweight="bold")
    fig.text(
        0.47,
        0.953,
        f"MRI Underlay: T1c | Native: {shape_use[0]}x{shape_use[1]}x{shape_use[2]} @ {sp[0]:.2f}x{sp[1]:.2f}x{sp[2]:.2f} mm ({axc}) | Slice [x={x}, y={y}, z={z}] | Feasibility Evidence Only",
        ha="center",
        va="top",
        color="#CBD5E1",
        fontsize=8.7,
    )
    handles = [mpatches.Patch(facecolor=BRATS_LABELS[i]["hex"], edgecolor="#FFFFFF", label=BRATS_LABELS[i]["full"]) for i in (1, 2, 3, 4)]
    leg = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.47, 0.010), ncol=2, frameon=True, facecolor="#1E293B", edgecolor="#475569", fontsize=8.2)
    for t in leg.get_texts():
        t.set_color("#F8FAFC")

    output_primary_path = Path(output_primary_path)
    output_primary_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_primary_path, dpi=160, facecolor="#0F172A")
    plt.close(fig)

    # --- Figure 2: 2-row Epistemic Uncertainty Breakdown (Mutual Info + Variation Ratio) ---
    fig2, axes2 = plt.subplots(2, 3, figsize=(15.2, 9.6), dpi=160, facecolor="#0F172A")
    fig2.subplots_adjust(left=0.035, right=0.905, top=0.84, bottom=0.05, wspace=0.06, hspace=0.30)

    mi_vmax = max(float(np.percentile(mi_3d[mi_3d > 0.005], 99.0)) if np.any(mi_3d > 0.005) else 0.1, 0.08)
    im_mi = None
    for c in range(3):
        ax = axes2[0, c]
        ax.set_facecolor("#000000")
        ax.imshow(views_bg[c], cmap="gray", vmin=0.0, vmax=1.0, origin="lower", interpolation="nearest")
        masked_mi = np.ma.masked_where(views_mi[c] < 0.005, views_mi[c])
        im_mi = ax.imshow(masked_mi, cmap="viridis", vmin=0.0, vmax=mi_vmax, alpha=0.82, origin="lower", interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for spn in ax.spines.values():
            spn.set_edgecolor("#475569")
        ax.set_title(vnames[c], color="#E2E8F0", fontsize=9.2, fontweight="bold", pad=4)
    fig2.text(
        0.47,
        axes2[0, 0].get_position().y1 + 0.022,
        f"ROW 1: EPISTEMIC MUTUAL INFORMATION / BALD [nats, max={sd['max_mutual_info_nats']:.4f}] (Inter-Pass Disagreement)",
        ha="center",
        va="bottom",
        color="#34D399",
        fontsize=9.3,
        fontweight="bold",
    )
    cax_mi = fig2.add_axes([0.922, axes2[0, 2].get_position().y0, 0.016, axes2[0, 2].get_position().height])
    cb_mi = fig2.colorbar(im_mi, cax=cax_mi)
    cb_mi.set_label("MI (nats)", color="#E2E8F0", fontsize=8.5)
    cb_mi.ax.yaxis.set_tick_params(color="#CBD5E1", labelsize=8.0)
    plt.setp(cb_mi.ax.get_yticklabels(), color="#CBD5E1")

    im_vr = None
    for c in range(3):
        ax = axes2[1, c]
        ax.set_facecolor("#000000")
        ax.imshow(views_bg[c], cmap="gray", vmin=0.0, vmax=1.0, origin="lower", interpolation="nearest")
        masked_vr = np.ma.masked_where(views_vr[c] <= 0.0, views_vr[c])
        im_vr = ax.imshow(masked_vr, cmap="plasma", vmin=0.0, vmax=0.8, alpha=0.85, origin="lower", interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for spn in ax.spines.values():
            spn.set_edgecolor("#475569")
        ax.set_title(vnames[c], color="#E2E8F0", fontsize=9.2, fontweight="bold", pad=4)
    fig2.text(
        0.47,
        axes2[1, 0].get_position().y1 + 0.022,
        f"ROW 2: INTER-PASS CLASS VARIATION RATIO [voxels>0: {sd['n_voxels_inter_pass_disagreement']:,}] — NOT Calibrated Confidence",
        ha="center",
        va="bottom",
        color="#F472B6",
        fontsize=9.3,
        fontweight="bold",
    )
    cax_vr = fig2.add_axes([0.922, axes2[1, 2].get_position().y0, 0.016, axes2[1, 2].get_position().height])
    cb_vr = fig2.colorbar(im_vr, cax=cax_vr)
    cb_vr.set_label("Variation Ratio", color="#E2E8F0", fontsize=8.5)
    cb_vr.ax.yaxis.set_tick_params(color="#CBD5E1", labelsize=8.0)
    plt.setp(cb_vr.ax.get_yticklabels(), color="#CBD5E1")

    fig2.text(0.47, 0.965, f"MC-Dropout Epistemic Dispersion Breakdown (T=5) — {cid}", ha="center", va="top", color="#FFFFFF", fontsize=11.8, fontweight="bold")
    fig2.text(0.47, 0.925, f"Slice [x={x}, y={y}, z={z}] | Changed voxels (Det vs MC-Mean): {sd['n_voxels_det_vs_mc_changed']:,} | Do NOT interpret 1 - variation as calibrated confidence or clinical safety", ha="center", va="top", color="#CBD5E1", fontsize=8.5)

    output_uncertainty_path = Path(output_uncertainty_path)
    output_uncertainty_path.parent.mkdir(parents=True, exist_ok=True)
    fig2.savefig(output_uncertainty_path, dpi=160, facecolor="#0F172A")
    plt.close(fig2)

    return {
        "case_id": cid,
        "slice_xyz": [int(x), int(y), int(z)],
        "primary_panel_path": str(output_primary_path),
        "uncertainty_panel_path": str(output_uncertainty_path),
    }


__all__ = [
    "MC_DROPOUT_V2_VERSION",
    "MC_SAMPLING_POLICY_V2",
    "MCDropoutConfigV2",
    "PREDETERMINED_FEASIBILITY_CASES_V2",
    "evaluate_deterministic_vs_mc_case_v2",
    "inspect_dropout_and_norm_modules_v2",
    "mc_dropout_sliding_window_infer_v2",
    "plot_mc_dropout_case_panels_v2",
    "predict_case_mc_dropout_to_native_v2",
]
