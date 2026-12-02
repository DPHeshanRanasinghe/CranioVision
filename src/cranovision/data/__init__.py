"""
CranioVision data loading and preprocessing.

Uses PEP 562 lazy attribute loading for MONAI-dependent transform helpers so
lightweight submodules (such as ``labels_v2`` used by nnU-Net v2 and native
``metrics_v2`` evaluation) import cleanly even when MONAI is not installed.
"""
from __future__ import annotations

from typing import Any

from .dataset import (
    scan_brats_dataset,
    split_dataset,
    save_split,
    load_split,
    get_splits,
)

_LAZY_TRANSFORM_EXPORTS = frozenset({
    "get_train_transforms",
    "get_val_transforms",
    "get_test_transforms",
})


def __getattr__(name: str) -> Any:
    if name in _LAZY_TRANSFORM_EXPORTS:
        from . import transforms as _transforms

        return getattr(_transforms, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(list(globals().keys()) + list(_LAZY_TRANSFORM_EXPORTS))


__all__ = [
    "scan_brats_dataset",
    "split_dataset",
    "save_split",
    "load_split",
    "get_splits",
    "get_train_transforms",
    "get_val_transforms",
    "get_test_transforms",
]
