"""
CranioVision Milestone 2C.1 — Isolated v2 Five-Class Softmax Dice + Cross-Entropy
Baseline Loss Module.

Isolated from legacy ``src/cranovision/training/{trainer.py, metrics.py}`` and
``config.py``. Uses the canonical five-class BraTS-GLI 2024 label specification
(``0=BG, 1=NETC, 2=SNFH, 3=ET, 4=RC`` from ``labels_v2.py``), aligned with the
approved Milestone 2A pilot decision (5-class softmax first; region-based targets
retained as a later controlled experiment).

Design guarantees:
  - Strict separation between raw ``logits`` (B, 5, D, H, W), normalized
    ``probabilities`` via softmax, and integer ``targets`` in {0, 1, 2, 3, 4}.
  - Numerically stable float32 computation (direct log-sum-exp CE on logits,
    Laplace-smoothed soft Dice on softmax probabilities).
  - Explicit, configurable documentation of background inclusion, Laplace
    smoothing, batch vs. per-sample Dice reduction, class weighting, and
    padding treatment (optional boolean ``valid_mask``).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.labels_v2 import (
    CLASS_CODES_V2,
    LABEL_SCHEMA_VERSION,
    NUM_CLASSES_V2,
)

LOSSES_V2_VERSION = "cranovision_losses_v2.0.0"


@dataclass(frozen=True)
class DiceCELossConfigV2:
    """Immutable, documented configuration for 5-class softmax Dice + CE baseline loss."""

    num_classes: int = NUM_CLASSES_V2
    dice_weight: float = 1.0
    ce_weight: float = 1.0
    # Exclude class 0 (BG) from soft Dice by default so >90% background voxels do
    # not dilute foreground gradients; CE still supervises all 5 classes 0..4.
    include_background_in_dice: bool = False
    smooth_nr: float = 1e-5
    smooth_dr: float = 1e-5
    # "per_sample": compute soft Dice per (sample, class) then average over batch.
    # "batch": aggregate intersection & denominator across (B, D, H, W) per class (nnU-Net style).
    dice_mode: str = "per_sample"
    # "mean" or "weighted_mean" (when dice_class_weights is supplied)
    class_reduction: str = "mean"
    dice_class_weights: Optional[Tuple[float, ...]] = None
    ce_class_weights: Optional[Tuple[float, ...]] = None
    ce_label_smoothing: float = 0.0
    padding_policy: str = (
        "Default (valid_mask=None): symmetric constant-padded voxels carry integer label 0 (BG). "
        "They are supervised as background in CE AND still participate in the foreground soft-Dice "
        "spatial denominator (excluding BG as a Dice class via include_background_in_dice=False "
        "does NOT exclude padded voxels: any non-zero foreground softmax probability predicted on "
        "padded voxels increases the denominator and receives gradients). ONLY an explicit boolean "
        "padding-validity mask (valid_mask, True on the unpadded cropped grid and False only on "
        "padded border voxels — distinct from the MRI foreground_mask which marks nonzero-MRI brain "
        "voxels only) excludes padded voxels from BOTH Dice and CE."
    )

    def __post_init__(self) -> None:
        if int(self.num_classes) != NUM_CLASSES_V2:
            raise ValueError(
                f"Milestone 2C.1 baseline loss requires num_classes={NUM_CLASSES_V2}, got {self.num_classes}."
            )
        if self.dice_weight < 0.0 or self.ce_weight < 0.0 or (self.dice_weight + self.ce_weight) <= 0.0:
            raise ValueError(
                f"dice_weight ({self.dice_weight}) and ce_weight ({self.ce_weight}) must be >= 0 with positive sum."
            )
        if self.smooth_nr < 0.0 or self.smooth_dr <= 0.0:
            raise ValueError(
                f"Expected smooth_nr >= 0 and smooth_dr > 0, got smooth_nr={self.smooth_nr}, smooth_dr={self.smooth_dr}."
            )
        if self.dice_mode not in ("per_sample", "batch"):
            raise ValueError(f"dice_mode must be 'per_sample' or 'batch', got {self.dice_mode!r}.")
        if self.class_reduction not in ("mean", "weighted_mean"):
            raise ValueError(
                f"class_reduction must be 'mean' or 'weighted_mean', got {self.class_reduction!r}."
            )
        if not (0.0 <= float(self.ce_label_smoothing) < 1.0):
            raise ValueError(f"ce_label_smoothing must be in [0, 1), got {self.ce_label_smoothing}.")

        expected_dice_c = self.num_classes if self.include_background_in_dice else (self.num_classes - 1)
        if self.dice_class_weights is not None:
            if len(self.dice_class_weights) != expected_dice_c:
                raise ValueError(
                    f"dice_class_weights must have length {expected_dice_c}, got {len(self.dice_class_weights)}."
                )
            if any(w < 0.0 for w in self.dice_class_weights) or sum(self.dice_class_weights) <= 0.0:
                raise ValueError(f"dice_class_weights must be non-negative with positive sum, got {self.dice_class_weights}.")
        elif self.class_reduction == "weighted_mean":
            raise ValueError("class_reduction='weighted_mean' requires dice_class_weights to be provided.")

        if self.ce_class_weights is not None:
            if len(self.ce_class_weights) != self.num_classes:
                raise ValueError(
                    f"ce_class_weights must have length {self.num_classes}, got {len(self.ce_class_weights)}."
                )
            if any(w < 0.0 for w in self.ce_class_weights) or sum(self.ce_class_weights) <= 0.0:
                raise ValueError(f"ce_class_weights must be non-negative with positive sum, got {self.ce_class_weights}.")

    def included_dice_class_codes(self) -> Tuple[str, ...]:
        start = 0 if self.include_background_in_dice else 1
        return CLASS_CODES_V2[start : self.num_classes]

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        for k, v in list(d.items()):
            if isinstance(v, tuple):
                d[k] = list(v)
        d["losses_version"] = LOSSES_V2_VERSION
        d["label_schema_version"] = LABEL_SCHEMA_VERSION
        d["included_dice_classes"] = list(self.included_dice_class_codes())
        return d


DEFAULT_DICE_CE_LOSS_CONFIG_V2 = DiceCELossConfigV2()


# ══════════════════════════════════════════════════════════════════════════════
# EXPLICIT LOGITS / PROBABILITIES / INTEGER-LABEL CONVERSION HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def logits_to_probabilities_v2(logits: torch.Tensor) -> torch.Tensor:
    """Convert raw unnormalized 5-class logits ``(B, 5, D, H, W)`` to softmax probabilities."""
    if not torch.is_tensor(logits) or not logits.is_floating_point():
        raise TypeError("logits must be a floating-point torch.Tensor.")
    if logits.ndim != 5 or logits.shape[1] != NUM_CLASSES_V2:
        raise ValueError(
            f"Expected logits shape (B, {NUM_CLASSES_V2}, D, H, W), got {tuple(logits.shape)}."
        )
    return torch.softmax(logits.float(), dim=1)


def probabilities_to_labels_v2(probabilities: torch.Tensor) -> torch.Tensor:
    """Convert softmax probabilities ``(B, 5, D, H, W)`` to integer class labels ``(B, 1, D, H, W)``."""
    if not torch.is_tensor(probabilities) or not probabilities.is_floating_point():
        raise TypeError("probabilities must be a floating-point torch.Tensor.")
    if probabilities.ndim != 5 or probabilities.shape[1] != NUM_CLASSES_V2:
        raise ValueError(
            f"Expected probabilities shape (B, {NUM_CLASSES_V2}, D, H, W), got {tuple(probabilities.shape)}."
        )
    return torch.argmax(probabilities, dim=1, keepdim=True).to(torch.long)


def logits_to_labels_v2(logits: torch.Tensor) -> torch.Tensor:
    """Convert raw 5-class logits ``(B, 5, D, H, W)`` to integer labels ``(B, 1, D, H, W)``."""
    return probabilities_to_labels_v2(logits_to_probabilities_v2(logits))


# ══════════════════════════════════════════════════════════════════════════════
# FIVE-CLASS SOFTMAX DICE + CROSS-ENTROPY BASELINE LOSS
# ══════════════════════════════════════════════════════════════════════════════

class SoftmaxDiceCELossV2(nn.Module):
    """
    Configurable 5-class softmax Dice + Cross-Entropy loss for BraTS-GLI 2024.

    Inputs:
      - ``logits``     : raw unnormalized float tensor ``(B, 5, D, H, W)``
      - ``targets``    : integer labels ``(B, 1, D, H, W)`` or ``(B, D, H, W)``
                         with values strictly in ``{0, 1, 2, 3, 4}``
      - ``valid_mask`` : optional boolean padding-validity mask ``(B, 1, D, H, W)``
                         or ``(B, D, H, W)`` marking unpadded voxels to include in
                         both Dice and CE (distinct from ``foreground_mask``, which
                         marks nonzero-MRI brain voxels only). When omitted, padded
                         voxels remain in both CE and foreground soft-Dice spatial
                         denominators even when ``include_background_in_dice=False``.
    """

    def __init__(self, config: DiceCELossConfigV2 = DEFAULT_DICE_CE_LOSS_CONFIG_V2) -> None:
        super().__init__()
        self.config = config
        if config.dice_class_weights is not None:
            dw = torch.tensor(config.dice_class_weights, dtype=torch.float32)
            dw = dw / dw.sum()
            self.register_buffer("_dice_class_weights", dw)
        else:
            self._dice_class_weights = None

        if config.ce_class_weights is not None:
            cw = torch.tensor(config.ce_class_weights, dtype=torch.float32)
            self.register_buffer("_ce_class_weights", cw)
        else:
            self._ce_class_weights = None

    def _validate_inputs(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        valid_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if not torch.is_tensor(logits) or not logits.is_floating_point():
            raise TypeError(f"logits must be a floating-point tensor, got {type(logits)} / {getattr(logits, 'dtype', None)}.")
        if logits.ndim != 5 or logits.shape[1] != self.config.num_classes:
            raise ValueError(
                f"Expected logits shape (B, {self.config.num_classes}, D, H, W), got {tuple(logits.shape)}."
            )
        if not torch.isfinite(logits).all():
            raise ValueError("logits contains non-finite values (NaN or Inf).")

        if not torch.is_tensor(targets):
            raise TypeError(f"targets must be an integer torch.Tensor, got {type(targets)}.")
        if targets.dtype == torch.bool or targets.is_floating_point():
            raise TypeError(
                f"targets must be integer class indices in 0..{self.config.num_classes - 1}, got dtype={targets.dtype}."
            )
        if targets.ndim == 5 and targets.shape[1] == 1:
            tgt = targets[:, 0]
        elif targets.ndim == 4:
            tgt = targets
        else:
            raise ValueError(
                f"Expected targets shape (B, 1, D, H, W) or (B, D, H, W), got {tuple(targets.shape)}."
            )
        expected_spatial = (logits.shape[0],) + tuple(logits.shape[2:])
        if tuple(tgt.shape) != expected_spatial:
            raise ValueError(
                f"targets shape {tuple(tgt.shape)} does not match logits batch/spatial shape {expected_spatial}."
            )
        tgt_long = tgt.to(dtype=torch.long)
        if int(tgt_long.min().item()) < 0 or int(tgt_long.max().item()) >= self.config.num_classes:
            raise ValueError(
                f"targets contain out-of-range class index (min={int(tgt_long.min().item())}, "
                f"max={int(tgt_long.max().item())}); allowed 0..{self.config.num_classes - 1}."
            )

        mask_bool: Optional[torch.Tensor] = None
        if valid_mask is not None:
            if not torch.is_tensor(valid_mask) or valid_mask.dtype != torch.bool:
                raise TypeError(f"valid_mask must be a boolean torch.Tensor, got {getattr(valid_mask, 'dtype', type(valid_mask))}.")
            if valid_mask.ndim == 5 and valid_mask.shape[1] == 1:
                mask_bool = valid_mask[:, 0]
            elif valid_mask.ndim == 4:
                mask_bool = valid_mask
            else:
                raise ValueError(
                    f"Expected valid_mask shape (B, 1, D, H, W) or (B, D, H, W), got {tuple(valid_mask.shape)}."
                )
            if tuple(mask_bool.shape) != expected_spatial:
                raise ValueError(
                    f"valid_mask shape {tuple(mask_bool.shape)} does not match expected {expected_spatial}."
                )
            if not bool(mask_bool.any().item()):
                raise ValueError("valid_mask contains zero True voxels; loss is undefined.")

        return logits.float(), tgt_long, mask_bool

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        *,
        return_components: bool = False,
    ) -> Union[torch.Tensor, Dict[str, Any]]:
        cfg = self.config
        logits_f, tgt_long, mask_b = self._validate_inputs(logits, targets, valid_mask)

        # ── 1. Cross-Entropy directly on raw logits (numerically stable) ─────
        ce_w = self._ce_class_weights.to(logits_f.device) if self._ce_class_weights is not None else None
        ce_voxel = F.cross_entropy(
            logits_f,
            tgt_long,
            weight=ce_w,
            reduction="none",
            label_smoothing=float(cfg.ce_label_smoothing),
        )
        if mask_b is not None:
            ce_loss = ce_voxel[mask_b].mean()
        else:
            ce_loss = ce_voxel.mean()

        # ── 2. Softmax Multi-Class Soft Dice ─────────────────────────────────
        probs = torch.softmax(logits_f, dim=1)  # (B, 5, D, H, W)
        one_hot = F.one_hot(tgt_long, num_classes=cfg.num_classes).permute(0, 4, 1, 2, 3).to(logits_f.dtype)

        start_c = 0 if cfg.include_background_in_dice else 1
        probs_inc = probs[:, start_c:]
        one_hot_inc = one_hot[:, start_c:]

        if mask_b is not None:
            m_f = mask_b.unsqueeze(1).to(logits_f.dtype)
            probs_inc = probs_inc * m_f
            one_hot_inc = one_hot_inc * m_f

        if cfg.dice_mode == "per_sample":
            reduce_dims = (2, 3, 4)
            inter = (probs_inc * one_hot_inc).sum(dim=reduce_dims)                 # (B, C_inc)
            denom = probs_inc.sum(dim=reduce_dims) + one_hot_inc.sum(dim=reduce_dims)
            dice_per_sample_class = (2.0 * inter + cfg.smooth_nr) / (denom + cfg.smooth_dr)
            dice_per_class = dice_per_sample_class.mean(dim=0)                     # (C_inc,)
        else:
            reduce_dims = (0, 2, 3, 4)
            inter = (probs_inc * one_hot_inc).sum(dim=reduce_dims)                 # (C_inc,)
            denom = probs_inc.sum(dim=reduce_dims) + one_hot_inc.sum(dim=reduce_dims)
            dice_per_class = (2.0 * inter + cfg.smooth_nr) / (denom + cfg.smooth_dr)

        dice_loss_per_class = 1.0 - dice_per_class
        if cfg.class_reduction == "weighted_mean" and self._dice_class_weights is not None:
            dw = self._dice_class_weights.to(logits_f.device)
            dice_loss = (dice_loss_per_class * dw).sum()
        else:
            dice_loss = dice_loss_per_class.mean()

        total_loss = cfg.dice_weight * dice_loss + cfg.ce_weight * ce_loss
        if not torch.isfinite(total_loss):
            raise RuntimeError(
                f"Non-finite loss produced (total={total_loss.item()}, dice={dice_loss.item()}, ce={ce_loss.item()})."
            )

        if not return_components:
            return total_loss

        codes = cfg.included_dice_class_codes()
        return {
            "loss": total_loss,
            "dice_loss": dice_loss,
            "ce_loss": ce_loss,
            "per_class_dice": {
                code: float(dice_per_class[i].detach().item()) for i, code in enumerate(codes)
            },
            "per_class_dice_loss": {
                code: float(dice_loss_per_class[i].detach().item()) for i, code in enumerate(codes)
            },
        }
