"""
CranioVision training utilities.

Uses PEP 562 lazy attribute loading for MONAI-dependent Attention U-Net modules
(``metrics`` and ``trainer``) so framework-isolated submodules (such as
``metrics_v2`` and ``nnunet_v2_fold0_pilot``) import cleanly on fresh Kaggle
runtimes without requiring MONAI.
"""
from __future__ import annotations

from typing import Any

_LAZY_METRICS_EXPORTS = frozenset({
    "make_dice_metric",
    "make_hd95_metric",
    "compute_case_dice",
    "compute_brats_region_dice",
    "build_region_mask",
    "format_per_class_dice",
    "format_region_dice",
    "post_pred",
    "post_label",
    "BRATS_REGIONS",
})

_LAZY_TRAINER_EXPORTS = frozenset({
    "TrainConfig",
    "TrainHistory",
    "train",
    "train_one_epoch",
    "validate",
    "build_inferer",
})


def __getattr__(name: str) -> Any:
    if name in _LAZY_METRICS_EXPORTS:
        from . import metrics as _metrics

        return getattr(_metrics, name)
    if name in _LAZY_TRAINER_EXPORTS:
        from . import trainer as _trainer

        return getattr(_trainer, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(list(globals().keys()) + list(_LAZY_METRICS_EXPORTS) + list(_LAZY_TRAINER_EXPORTS))


__all__ = [
    # metrics
    "make_dice_metric",
    "make_hd95_metric",
    "compute_case_dice",
    "compute_brats_region_dice",
    "build_region_mask",
    "format_per_class_dice",
    "format_region_dice",
    "post_pred",
    "post_label",
    "BRATS_REGIONS",
    # trainer
    "TrainConfig",
    "TrainHistory",
    "train",
    "train_one_epoch",
    "validate",
    "build_inferer",
]
