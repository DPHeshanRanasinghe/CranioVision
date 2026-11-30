"""
CranioVision Milestone 2C.2 — Reusable End-to-End Engineering Smoke-Test Module
for Local, Colab, and Kaggle Execution.

Strictly scoped to engineering verification on fixed examinations from ONLY
1–2 Fold 0 training patients (NO validation/test predictions accessed; NO full
baseline or cross-validation training).

Key guarantees:
  1. Uses the approved patient-grouped manifest (``patient_splits.py``) and
     pins fixed Fold 0 training case IDs + exact SHA-256 checksums.
  2. Dataset download provenance remains explicitly ``PENDING_USER_KAGGLE_LINK``
     until the user supplies a Kaggle link (never invented).
  3. Builds Attention U-Net with EXPLICIT ``in_channels=4`` and
     ``out_channels=5`` (never relying on legacy 4-class factory defaults),
     fresh weights, and explicit distinction between ``"smoke_reduced"``
     (reduced local test architecture) and ``"baseline_full"`` (eventual
     pilot baseline architecture).
  4. Verifies single-batch forward/loss/backward/optimizer update, optional
     opt-in micro-overfit on fixed training patches (augmentation disabled)
     with predeclared budget & criteria, checkpoint save/load/resume
     equivalence, and full-volume image-only sliding-window inference with
     native-space NIfTI restoration.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import sys
import tarfile
import time
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
from monai.networks.nets import AttentionUnet

from ..analysis.dataset_audit import compute_file_sha256, parse_case_id
from ..data.labels_v2 import (
    CLASS_CODES_V2,
    FOREGROUND_LABELS_V2,
    LABEL_SCHEMA_VERSION,
    NUM_CLASSES_V2,
    validate_raw_labels,
)
from ..data.loaders_v2 import (
    AugmentationConfigV2,
    PatchSamplingConfigV2,
    PatientBalancedSamplerConfigV2,
    build_train_loader_v2,
    sample_patch_v2,
    seed_everything_v2,
    validate_case_dicts_against_manifest_v2,
)
from ..data.patient_splits import DEFAULT_MANIFEST_PATH
from ..data.preprocessing_v2 import (
    DEFAULT_PREPROCESS_CONFIG_V2,
    LABEL_DTYPE_V2,
    MODALITY_ORDER_V2,
    PreprocessConfigV2,
    check_case_geometry_v2,
    load_case_v2,
    load_verified_manifest_v2,
    preprocess_loaded_case,
    resolve_case_paths_v2,
)
from ..inference.sliding_window_v2 import (
    SlidingWindowConfigV2,
    predict_case_to_native_v2,
    score_native_prediction_against_reference_v2,
)
from .checkpoints_v2 import (
    get_git_commit_sha,
    verify_checkpoint_resume_equivalence_v2,
)
from .losses_v2 import (
    DiceCELossConfigV2,
    SoftmaxDiceCELossV2,
    logits_to_labels_v2,
)
from .metrics_v2 import compute_binary_region_metrics
from .runtime_checks_v2 import get_git_provenance_v2

SMOKE_TEST_V2_VERSION = "cranovision_smoke_v2.0.0"
DATASET_DOWNLOAD_PROVENANCE = "PENDING_USER_KAGGLE_LINK"

# Fixed examinations from ONLY 2 Fold 0 training patients (verified in
# brats_gli_2024_5fold_patient_grouped_v1.json, Fold 0 train).
SMOKE_TEST_FOLD = 0
SMOKE_TEST_PARTITION = "train"
SMOKE_TEST_CASE_SPECS_V2: Dict[str, Dict[str, Any]] = {
    "BraTS-GLI-02524-105": {
        "patient_id": "BraTS-GLI-02524",
        "fold": 0,
        "partition": "train",
        "role": "Primary rich 4-class Fold 0 train examination (NETC=13,531; SNFH=49,750; ET=6,581; RC=22,356 vox)",
        "files": {
            "t1n": {
                "filename": "BraTS-GLI-02524-105-t1n.nii",
                "bytes": 28884480,
                "sha256": "be4052203a2bb54b03a3be5695d7b130bb69b676746b61c8e7bf8c677867a304",
            },
            "t1c": {
                "filename": "BraTS-GLI-02524-105-t1c.nii",
                "bytes": 28884480,
                "sha256": "ae134b024e0978193acef2f0fa5208d8d25476b4ace4f8423ace92ef01a79baa",
            },
            "t2w": {
                "filename": "BraTS-GLI-02524-105-t2w.nii",
                "bytes": 28884480,
                "sha256": "d857ad29e22ee92f93a016f0e9f59809046ea4f6104d9dccbdc29c68b54eb40f",
            },
            "t2f": {
                "filename": "BraTS-GLI-02524-105-t2f.nii",
                "bytes": 28884480,
                "sha256": "8fbfab5d5d045ca4bbb808ac540f4f444ef2282e4a5181f5942d17f77b64dbad",
            },
            "seg": {
                "filename": "BraTS-GLI-02524-105-seg.nii",
                "bytes": 28884480,
                "sha256": "1e0aacac8126b79ccceb36b6720587964ef1e67b4f0e2f85a3492c5860ed9f89",
            },
        },
    },
    "BraTS-GLI-02205-101": {
        "patient_id": "BraTS-GLI-02205",
        "fold": 0,
        "partition": "train",
        "role": "Secondary Fold 0 train examination with tiny ET=12 vox, absent NETC=0, SNFH=13,022, RC=28,516 vox",
        "files": {
            "t1n": {
                "filename": "BraTS-GLI-02205-101-t1n.nii",
                "bytes": 28884480,
                "sha256": "e58e1e26751c95d2aca2f505b37433a6e2e5121d3e4169a08c1dfe55683bff13",
            },
            "t1c": {
                "filename": "BraTS-GLI-02205-101-t1c.nii",
                "bytes": 28884480,
                "sha256": "d7433d8e722351eddd665abc647dff1dd5883550e4a1452dcfa91e79ac3b5ada",
            },
            "t2w": {
                "filename": "BraTS-GLI-02205-101-t2w.nii",
                "bytes": 28884480,
                "sha256": "c20965ebf10e83f3f9f5e9b916d1f65f382f4bca284ed93428116ed0520acecd",
            },
            "t2f": {
                "filename": "BraTS-GLI-02205-101-t2f.nii",
                "bytes": 28884480,
                "sha256": "24530d806b1d3b354c3d88ced94da6b81cdfa5553f668250902dc27afeaadbd5",
            },
            "seg": {
                "filename": "BraTS-GLI-02205-101-seg.nii",
                "bytes": 14442416,
                "sha256": "73ee0328fc0109ec9b5c72929aacffbe5164d9241c43c724113abcd49b3bfdfb",
            },
        },
    },
}


# ══════════════════════════════════════════════════════════════════════════════
# EXPLICIT 5-CLASS ATTENTION U-NET FACTORY (NO LEGACY 4-CLASS DEFAULTS)
# ══════════════════════════════════════════════════════════════════════════════

VALID_NORMALIZATIONS_V2: Tuple[str, ...] = ("batch", "instance")


def canonicalize_model_architecture_v2(arch: Mapping[str, Any]) -> Dict[str, Any]:
    """
    Return a canonical model_architecture dictionary with explicit normalization
    fields populated. Legacy Milestone 3A BatchNorm3d dicts (which predated
    explicit normalization keys) default cleanly to ``batch`` (``affine=True``,
    ``track_running_stats=True``) so backward-compatible checkpoint verification
    remains intact while cross-normalization mismatches are strictly rejected.
    """
    d = dict(arch)
    if "normalization" not in d:
        d["normalization"] = "batch"
    if "norm_affine" not in d:
        d["norm_affine"] = True
    if "norm_track_running_stats" not in d:
        d["norm_track_running_stats"] = (str(d["normalization"]) == "batch")
    return d


@dataclass(frozen=True)
class AttentionUNetV2Config:
    """Explicit 4-input / 5-output Attention U-Net configuration (fresh weights)."""

    preset_name: str
    is_baseline_architecture: bool
    in_channels: int = len(MODALITY_ORDER_V2)    # 4 (t1n, t1c, t2w, t2f)
    out_channels: int = NUM_CLASSES_V2           # 5 (0=BG, 1=NETC, 2=SNFH, 3=ET, 4=RC)
    channels: Tuple[int, ...] = (32, 64, 128, 256, 512)
    strides: Tuple[int, ...] = (2, 2, 2, 2)
    dropout: float = 0.1
    normalization: str = "batch"                 # "batch" (MONAI default) or "instance"
    norm_affine: bool = True
    norm_track_running_stats: bool = True

    def __post_init__(self) -> None:
        if int(self.in_channels) != len(MODALITY_ORDER_V2):
            raise ValueError(f"Expected in_channels={len(MODALITY_ORDER_V2)}, got {self.in_channels}.")
        if int(self.out_channels) != NUM_CLASSES_V2:
            raise ValueError(
                f"v2 5-class specification requires out_channels={NUM_CLASSES_V2} "
                f"(never legacy 4-class default), got {self.out_channels}."
            )
        if len(self.strides) != len(self.channels) - 1:
            raise ValueError(
                f"len(strides)={len(self.strides)} must equal len(channels)-1={len(self.channels) - 1}."
            )
        if self.normalization not in VALID_NORMALIZATIONS_V2:
            raise ValueError(
                f"Unsupported normalization={self.normalization!r}; expected one of {VALID_NORMALIZATIONS_V2}."
            )
        if self.normalization == "batch" and (not self.norm_affine or not self.norm_track_running_stats):
            raise ValueError(
                "BatchNorm3d variant preserves MONAI defaults and requires norm_affine=True, norm_track_running_stats=True."
            )
        if self.normalization == "instance" and (not self.norm_affine or self.norm_track_running_stats):
            raise ValueError(
                "InstanceNorm3d variant requires norm_affine=True and norm_track_running_stats=False."
            )

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["channels"] = list(self.channels)
        d["strides"] = list(self.strides)
        return d


ATTENTION_UNET_PRESETS_V2: Dict[str, AttentionUNetV2Config] = {
    # Reduced architecture strictly for fast engineering smoke tests on <=4 GB VRAM / CPU
    "smoke_reduced": AttentionUNetV2Config(
        preset_name="smoke_reduced",
        is_baseline_architecture=False,
        in_channels=4,
        out_channels=5,
        channels=(16, 32, 64, 128),
        strides=(2, 2, 2),
        dropout=0.0,
        normalization="batch",
        norm_affine=True,
        norm_track_running_stats=True,
    ),
    # Reduced InstanceNorm3d variant for fast unit tests (affine=True, track_running_stats=False)
    "smoke_reduced_instancenorm": AttentionUNetV2Config(
        preset_name="smoke_reduced_instancenorm",
        is_baseline_architecture=False,
        in_channels=4,
        out_channels=5,
        channels=(16, 32, 64, 128),
        strides=(2, 2, 2),
        dropout=0.0,
        normalization="instance",
        norm_affine=True,
        norm_track_running_stats=False,
    ),
    # Full 5-level Attention U-Net BatchNorm3d baseline (Milestone 3A reference)
    "baseline_full": AttentionUNetV2Config(
        preset_name="baseline_full",
        is_baseline_architecture=True,
        in_channels=4,
        out_channels=5,
        channels=(32, 64, 128, 256, 512),
        strides=(2, 2, 2, 2),
        dropout=0.1,
        normalization="batch",
        norm_affine=True,
        norm_track_running_stats=True,
    ),
    # Full 5-level Attention U-Net InstanceNorm3d controlled ablation variant (Milestone 3C)
    "baseline_full_instancenorm": AttentionUNetV2Config(
        preset_name="baseline_full_instancenorm",
        is_baseline_architecture=False,
        in_channels=4,
        out_channels=5,
        channels=(32, 64, 128, 256, 512),
        strides=(2, 2, 2, 2),
        dropout=0.1,
        normalization="instance",
        norm_affine=True,
        norm_track_running_stats=False,
    ),
}


def _classify_attention_unet_norm_role(module_name: str) -> str:
    """Categorize a MONAI AttentionUnet normalization layer by architectural block."""
    if ".attention." in module_name:
        return "attention_gate"
    if ".upconv." in module_name:
        return "decoder_upconv"
    if ".merge." in module_name:
        return "decoder_merge_preexisting"
    if ".submodule.conv." in module_name:
        return "bottleneck_conv"
    if ".conv." in module_name:
        return "encoder_conv"
    return "other"


def inspect_model_normalization_v2(model: nn.Module) -> Dict[str, Any]:
    """
    Inventory every normalization layer in a 3D Attention U-Net, grouped by
    type and architectural block (encoder, bottleneck, attention gates, decoder).
    """
    layers: List[Dict[str, Any]] = []
    n_bn = 0
    n_in = 0
    n_in_affine = 0
    n_in_nonaffine = 0
    role_counts: Dict[str, int] = {}

    for name, mod in model.named_modules():
        if isinstance(mod, (nn.BatchNorm3d, nn.InstanceNorm3d, nn.GroupNorm, nn.LayerNorm)):
            cls_name = type(mod).__name__
            role = _classify_attention_unet_norm_role(name)
            role_counts[role] = role_counts.get(role, 0) + 1
            if isinstance(mod, nn.BatchNorm3d):
                n_bn += 1
            elif isinstance(mod, nn.InstanceNorm3d):
                n_in += 1
                if getattr(mod, "affine", False):
                    n_in_affine += 1
                else:
                    n_in_nonaffine += 1
            layers.append(
                {
                    "name": name,
                    "type": cls_name,
                    "role": role,
                    "num_features": int(getattr(mod, "num_features", 0)),
                    "eps": float(getattr(mod, "eps", 0.0)),
                    "affine": bool(getattr(mod, "affine", False)),
                    "track_running_stats": bool(getattr(mod, "track_running_stats", False)),
                }
            )

    if n_bn > 0 and n_in_affine == 0:
        detected_norm = "batch"
        detected_affine = True
        detected_track = True
    elif n_bn == 0 and n_in_affine > 0:
        detected_norm = "instance"
        detected_affine = True
        detected_track = False
    else:
        detected_norm = "custom"
        detected_affine = bool(n_in_affine > 0)
        detected_track = bool(n_bn > 0)

    return {
        "detected_normalization": detected_norm,
        "detected_norm_affine": detected_affine,
        "detected_norm_track_running_stats": detected_track,
        "total_norm_layers": len(layers),
        "n_batchnorm3d": n_bn,
        "n_instancenorm3d_total": n_in,
        "n_instancenorm3d_affine": n_in_affine,
        "n_instancenorm3d_nonaffine_preexisting_merge": n_in_nonaffine,
        "counts_by_role": role_counts,
        "layers": layers,
    }


def replace_batchnorm3d_with_instancenorm3d_v2(
    model: nn.Module,
    *,
    affine: bool = True,
    track_running_stats: bool = False,
) -> List[Dict[str, Any]]:
    """
    Deterministically replace EVERY ``nn.BatchNorm3d`` layer in ``model``
    (encoder convs, bottleneck convs, attention gates ``W_g``/``W_x``/``psi``,
    and decoder ``upconv`` blocks) with ``nn.InstanceNorm3d(num_features,
    eps=old.eps, affine=affine, track_running_stats=track_running_stats)``.

    Preserves MONAI's pre-existing ``*.merge.adn.N`` ``InstanceNorm3d(affine=False,
    track_running_stats=False)`` layers unchanged so total trainable parameter
    count matches the BatchNorm3d baseline identically and initial conv/norm
    parameters remain bit-for-bit matched under identical seeding.
    """
    replaced: List[Dict[str, Any]] = []
    targets: List[Tuple[str, nn.BatchNorm3d]] = [
        (name, mod) for name, mod in model.named_modules() if isinstance(mod, nn.BatchNorm3d)
    ]
    for full_name, old_bn in targets:
        parts = full_name.split(".")
        parent: nn.Module = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        child_name = parts[-1]
        new_in = nn.InstanceNorm3d(
            num_features=int(old_bn.num_features),
            eps=float(old_bn.eps),
            affine=bool(affine),
            track_running_stats=bool(track_running_stats),
        )
        if affine:
            with torch.no_grad():
                if old_bn.weight is not None and new_in.weight is not None:
                    new_in.weight.copy_(old_bn.weight)
                else:
                    nn.init.ones_(new_in.weight)
                if old_bn.bias is not None and new_in.bias is not None:
                    new_in.bias.copy_(old_bn.bias)
                else:
                    nn.init.zeros_(new_in.bias)
        setattr(parent, child_name, new_in)
        replaced.append(
            {
                "name": full_name,
                "role": _classify_attention_unet_norm_role(full_name),
                "from_type": "BatchNorm3d",
                "to_type": "InstanceNorm3d",
                "num_features": int(old_bn.num_features),
                "eps": float(old_bn.eps),
                "affine": bool(affine),
                "track_running_stats": bool(track_running_stats),
            }
        )
    return replaced


def build_attention_unet_v2(
    config: AttentionUNetV2Config,
    *,
    seed: Optional[int] = None,
) -> AttentionUnet:
    """
    Construct a freshly initialized 3D Attention U-Net with EXPLICIT 4 input
    channels, 5 output classes, and explicit normalization configuration
    (``batch`` preserving MONAI default vs. ``instance`` replacing all
    ``BatchNorm3d`` layers with ``InstanceNorm3d(affine=True,
    track_running_stats=False)``). Never relies on legacy 4-class defaults and
    never loads legacy checkpoints.
    """
    if seed is not None:
        seed_everything_v2(seed)
    model = AttentionUnet(
        spatial_dims=3,
        in_channels=int(config.in_channels),
        out_channels=int(config.out_channels),
        channels=tuple(int(c) for c in config.channels),
        strides=tuple(int(s) for s in config.strides),
        kernel_size=3,
        up_kernel_size=3,
        dropout=float(config.dropout),
    )
    if config.normalization == "instance":
        replace_batchnorm3d_with_instancenorm3d_v2(
            model,
            affine=bool(config.norm_affine),
            track_running_stats=bool(config.norm_track_running_stats),
        )
    return model


def count_model_parameters_v2(model: nn.Module) -> Dict[str, Any]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": int(total),
        "trainable": int(trainable),
        "total_M": round(total / 1e6, 3),
        "trainable_M": round(trainable / 1e6, 3),
    }


# ══════════════════════════════════════════════════════════════════════════════
# ENVIRONMENT, PATHS & DATA VALIDATION (LOCAL / COLAB / KAGGLE)
# ══════════════════════════════════════════════════════════════════════════════

def detect_runtime_environment_v2(repo_root: Optional[Path] = None) -> Dict[str, Any]:
    """Detect local / Colab / Kaggle runtime, GPU/VRAM, dependencies, and full git/source provenance."""
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/working").exists():
        runtime = "kaggle"
    elif "COLAB_RELEASE_TAG" in os.environ or Path("/content").exists():
        runtime = "colab"
    else:
        runtime = "local"

    import monai
    import scipy

    gpu_info: Dict[str, Any] = {"cuda_available": bool(torch.cuda.is_available())}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_info.update(
            {
                "device_count": int(torch.cuda.device_count()),
                "device_name": str(props.name),
                "total_vram_gb": round(props.total_memory / (1024**3), 2),
                "cuda_version": str(torch.version.cuda),
            }
        )

    provenance = get_git_provenance_v2(repo_root)
    return {
        "smoke_test_version": SMOKE_TEST_V2_VERSION,
        "runtime": runtime,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "sys_executable": sys.executable,
        "git_commit": provenance["git_commit"],
        "git_branch": provenance["git_branch"],
        "git_is_dirty": provenance["git_is_dirty"],
        "code_provenance": provenance,
        "dataset_download_provenance": DATASET_DOWNLOAD_PROVENANCE,
        "dependencies": {
            "torch": torch.__version__,
            "monai": monai.__version__,
            "nibabel": nib.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "gpu": gpu_info,
    }


def extract_private_archive_to_local_v2(
    archive_path: Path,
    dest_dir: Path,
    *,
    expected_case_ids: Sequence[str],
) -> Path:
    """
    Safely extract a user-supplied private archive (``.zip``, ``.tar``,
    ``.tar.gz``, ``.tgz``) to runtime-local storage (with path-traversal guards)
    and return the resolved directory containing the requested case folders.
    """
    archive_path = Path(archive_path)
    dest_dir = Path(dest_dir)
    if not archive_path.exists():
        raise FileNotFoundError(f"Private archive not found: {archive_path}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()

    name_lower = archive_path.name.lower()
    if name_lower.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for member in zf.infolist():
                target = (dest_dir / member.filename).resolve()
                if not target.is_relative_to(dest_resolved):
                    raise ValueError(f"Unsafe zip path traversal entry: {member.filename!r}")
            zf.extractall(dest_dir)
    elif name_lower.endswith((".tar", ".tar.gz", ".tgz")):
        with tarfile.open(archive_path, "r:*") as tf:
            for member in tf.getmembers():
                target = (dest_dir / member.name).resolve()
                if not target.is_relative_to(dest_resolved):
                    raise ValueError(f"Unsafe tar path traversal entry: {member.name!r}")
            tf.extractall(dest_dir)
    else:
        raise ValueError(f"Unsupported archive format: {archive_path.name}")

    # Locate the directory that directly contains the expected case directories
    first_cid = expected_case_ids[0]
    if (dest_dir / first_cid).is_dir():
        return dest_dir
    for candidate in dest_dir.rglob(first_cid):
        if candidate.is_dir():
            return candidate.parent
    raise FileNotFoundError(
        f"Extracted {archive_path} into {dest_dir}, but could not find case folder '{first_cid}'."
    )


def prepare_and_validate_smoke_cases_v2(
    data_dir: Path,
    *,
    case_ids: Sequence[str] = tuple(SMOKE_TEST_CASE_SPECS_V2.keys()),
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    verify_checksums: bool = True,
    preprocess_config: PreprocessConfigV2 = DEFAULT_PREPROCESS_CONFIG_V2,
) -> Dict[str, Any]:
    """
    Validate selected Fold 0 training cases BEFORE running any smoke test:
      - Approved manifest verifies and matches expected hash.
      - Selected cases belong strictly to Fold 0 ``train`` (1–2 patients only;
        refuses any ``val`` or ``test`` case).
      - Required modalities (``t1n, t1c, t2w, t2f``) and ``seg`` exist.
      - Geometry (shape & affine), finite images, and raw labels ``0..4`` pass.
      - File SHA-256 checksums match recorded reference checksums (for ``.nii``
        files; flags if ``.nii.gz`` differs in raw compressed bytes).
    """
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")
    if len(case_ids) == 0:
        raise ValueError("case_ids cannot be empty.")

    manifest = load_verified_manifest_v2(manifest_path)
    unique_pts = {parse_case_id(c)[0] for c in case_ids}
    if len(unique_pts) > 2:
        raise ValueError(
            f"Milestone 2C.2 smoke test is restricted to 1–2 Fold 0 training patients, got {len(unique_pts)}: {sorted(unique_pts)}."
        )

    case_dicts: List[Dict[str, Any]] = []
    case_reports: List[Dict[str, Any]] = []

    for cid in case_ids:
        pid = parse_case_id(cid)[0]
        paths = resolve_case_paths_v2(data_dir / cid, cid, require_label=True)
        cd = {
            "case_id": cid,
            "patient_id": pid,
            "fold": SMOKE_TEST_FOLD,
            "partition": SMOKE_TEST_PARTITION,
            "image": [str(paths[m]) for m in MODALITY_ORDER_V2],
            "label": str(paths["seg"]),
        }
        case_dicts.append(cd)

        # Geometry, finite-image, and raw-label validation
        loaded = load_case_v2(paths, case_id=cid, include_label=True)
        geo = check_case_geometry_v2(
            loaded.images, loaded.image_affines, loaded.label, loaded.label_affine,
            affine_tolerance=preprocess_config.affine_tolerance,
        )
        if not geo["modalities_aligned"] or not geo["image_label_aligned"]:
            raise ValueError(f"[{cid}] Geometry validation failed: {geo}")
        if any(not np.all(np.isfinite(img)) for img in loaded.images):
            raise ValueError(f"[{cid}] Non-finite image voxels detected.")
        validate_raw_labels(loaded.label, context=cid)

        # Checksum verification against recorded Fold 0 train spec
        spec = SMOKE_TEST_CASE_SPECS_V2.get(cid)
        checksum_report: Dict[str, Any] = {}
        for sfx in (*MODALITY_ORDER_V2, "seg"):
            p = Path(paths[sfx])  # type: ignore[arg-type]
            actual_sha = compute_file_sha256(p)
            exp = spec["files"][sfx]["sha256"] if (spec and sfx in spec["files"]) else None
            matched = (actual_sha == exp) if exp is not None else None
            if verify_checksums and exp is not None and not p.name.endswith(".gz") and not matched:
                raise ValueError(
                    f"[{cid}:{sfx}] SHA-256 mismatch: actual={actual_sha}, expected={exp}."
                )
            checksum_report[sfx] = {
                "filename": p.name,
                "bytes": int(p.stat().st_size),
                "sha256": actual_sha,
                "expected_sha256": exp,
                "matched": matched,
                "note": "compressed .nii.gz (uncompressed .nii checksum differs)" if (p.name.endswith(".gz") and not matched) else "ok",
            }

        case_reports.append(
            {
                "case_id": cid,
                "patient_id": pid,
                "fold": SMOKE_TEST_FOLD,
                "partition": SMOKE_TEST_PARTITION,
                "native_shape": geo["native_shape"],
                "native_axcodes": geo["native_axcodes"],
                "modalities_aligned": geo["modalities_aligned"],
                "image_label_aligned": geo["image_label_aligned"],
                "checksums": checksum_report,
            }
        )

    # Enforce approved manifest membership (strictly Fold 0 train!)
    validate_case_dicts_against_manifest_v2(
        case_dicts, manifest, fold=SMOKE_TEST_FOLD, partition=SMOKE_TEST_PARTITION
    )

    return {
        "manifest_id": manifest["manifest_id"],
        "manifest_structure_sha256": manifest["manifest_structure_sha256"],
        "fold": SMOKE_TEST_FOLD,
        "partition": SMOKE_TEST_PARTITION,
        "n_patients": len(unique_pts),
        "n_cases": len(case_dicts),
        "case_dicts": case_dicts,
        "case_reports": case_reports,
    }


# ══════════════════════════════════════════════════════════════════════════════
# SINGLE-BATCH CHECK & OPT-IN MICRO-OVERFIT (REQ 5)
# ══════════════════════════════════════════════════════════════════════════════

def run_single_batch_check_v2(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_fn: SoftmaxDiceCELossV2,
    batch_image: torch.Tensor,
    batch_label: torch.Tensor,
    device: torch.device,
    use_amp: bool = False,
) -> Dict[str, Any]:
    """
    Verify one training batch end-to-end: finite input, forward logits (B,5,...),
    finite 5-class Dice+CE loss, finite non-zero gradients, and parameter update.
    """
    t0 = time.perf_counter()
    use_amp_eff = bool(use_amp and device.type == "cuda")
    x = batch_image.to(device)
    y = batch_label.to(device)

    if not torch.isfinite(x).all():
        raise ValueError("Batch image contains non-finite values.")
    validate_raw_labels(y, context="single_batch_label")

    params_before = {k: p.detach().float().cpu().clone() for k, p in model.named_parameters() if p.requires_grad}

    model.train()
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", enabled=use_amp_eff):
        logits = model(x)
        comp = loss_fn(logits, y, return_components=True)
        loss = comp["loss"]

    if logits.ndim != 5 or logits.shape[1] != NUM_CLASSES_V2 or tuple(logits.shape[2:]) != tuple(x.shape[2:]):
        raise RuntimeError(f"Unexpected logits shape {tuple(logits.shape)} for input {tuple(x.shape)}.")
    if not torch.isfinite(logits).all() or not torch.isfinite(loss):
        raise RuntimeError("Non-finite logits or loss in single-batch check.")

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp_eff) if use_amp_eff else None
    if scaler is not None:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
    else:
        loss.backward()

    grad_norms = []
    n_params_with_grad = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            continue
        if not torch.isfinite(p.grad).all():
            raise RuntimeError(f"Non-finite gradient in parameter '{name}'.")
        n_params_with_grad += 1
        grad_norms.append(float(p.grad.detach().float().norm().item()))

    total_grad_norm = float(np.sqrt(sum(g * g for g in grad_norms))) if grad_norms else 0.0
    if total_grad_norm <= 0.0:
        raise RuntimeError("Zero total gradient norm after backward().")

    if scaler is not None:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()

    delta_sq = 0.0
    n_updated = 0
    for k, p in model.named_parameters():
        if k in params_before:
            d = float((p.detach().float().cpu() - params_before[k]).norm().item())
            if d > 0.0:
                n_updated += 1
            delta_sq += d * d
    param_update_norm = float(np.sqrt(delta_sq))
    if param_update_norm <= 0.0:
        raise RuntimeError("No parameters updated after optimizer.step().")

    return {
        "all_passed": True,
        "input_shape": list(x.shape),
        "label_shape": list(y.shape),
        "logits_shape": list(logits.shape),
        "unique_batch_labels": sorted(int(v) for v in y.unique().cpu().tolist()),
        "loss": float(loss.detach().item()),
        "dice_loss": float(comp["dice_loss"].detach().item()),
        "ce_loss": float(comp["ce_loss"].detach().item()),
        "per_class_dice": comp["per_class_dice"],
        "n_params_with_grad": n_params_with_grad,
        "total_grad_norm": round(total_grad_norm, 6),
        "n_params_updated": n_updated,
        "param_update_l2_norm": round(param_update_norm, 6),
        "runtime_seconds": round(time.perf_counter() - t0, 3),
    }


@dataclass(frozen=True)
class MicroOverfitConfigV2:
    """
    Predeclared budget and engineering success criteria for the opt-in
    fixed-patch micro-overfit memorization sanity check (NOT generalization!).
    """

    enabled: bool = False
    n_steps: int = 30
    lr: float = 3e-3
    weight_decay: float = 0.0
    # Predeclared engineering success criteria (memorization check ONLY)
    min_relative_loss_drop: float = 0.35      # final_loss <= (1 - 0.35) * initial_loss
    min_nonempty_dice_gain: float = 0.15      # final_nonempty_dice >= initial + 0.15
    use_amp: bool = False

    def __post_init__(self) -> None:
        if int(self.n_steps) < 1:
            raise ValueError(f"n_steps must be >= 1, got {self.n_steps}.")
        if float(self.lr) <= 0.0:
            raise ValueError(f"lr must be > 0, got {self.lr}.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _mean_nonempty_target_dice(pred_labels: torch.Tensor, target_labels: torch.Tensor) -> Tuple[float, Dict[str, float]]:
    """
    Mean discrete Dice over foreground classes ``1..4`` that are NON-EMPTY in
    ``target_labels`` (strictly excludes absent target classes from the average).
    """
    p_np = pred_labels.detach().cpu().numpy()
    t_np = target_labels.detach().cpu().numpy()
    if p_np.ndim == 5:
        p_np = p_np[:, 0]
    if t_np.ndim == 5:
        t_np = t_np[:, 0]
    per_cls: Dict[str, float] = {}
    for c in FOREGROUND_LABELS_V2:
        t_c = (t_np == c)
        if not np.any(t_c):
            continue
        p_c = (p_np == c)
        inter = float(np.count_nonzero(p_c & t_c))
        denom = float(np.count_nonzero(p_c) + np.count_nonzero(t_c))
        per_cls[CLASS_CODES_V2[c]] = (2.0 * inter / denom) if denom > 0.0 else 0.0
    mean_d = float(np.mean(list(per_cls.values()))) if per_cls else 0.0
    return mean_d, per_cls


def _eval_batch_state_v2(
    model: nn.Module,
    loss_fn: SoftmaxDiceCELossV2,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    use_amp_eff: bool,
) -> Dict[str, Any]:
    """
    Evaluate ``model`` in ``eval()`` mode under ``torch.no_grad()`` once so
    loss, nonempty-target Dice, and predicted labels come from the exact same
    model state and single forward pass.
    """
    model.eval()
    with torch.no_grad():
        with torch.amp.autocast("cuda", enabled=use_amp_eff):
            logits = model(x)
            if not torch.isfinite(logits).all():
                return {
                    "is_finite": False,
                    "loss": None,
                    "dice_loss": None,
                    "ce_loss": None,
                    "nonempty_target_dice": None,
                    "per_present_class_dice": {},
                    "pred_labels": None,
                }
            comp = loss_fn(logits, y, return_components=True)
            loss = comp["loss"]
        is_finite = bool(torch.isfinite(loss))
        if not is_finite:
            return {
                "is_finite": False,
                "loss": None,
                "dice_loss": None,
                "ce_loss": None,
                "nonempty_target_dice": None,
                "per_present_class_dice": {},
                "pred_labels": None,
            }
        pred_lbl = logits_to_labels_v2(logits).cpu()
        ne_dice, per_cls = _mean_nonempty_target_dice(pred_lbl, y)
        return {
            "is_finite": True,
            "loss": float(loss.detach().item()),
            "dice_loss": float(comp["dice_loss"].detach().item()),
            "ce_loss": float(comp["ce_loss"].detach().item()),
            "nonempty_target_dice": float(ne_dice),
            "per_present_class_dice": per_cls,
            "pred_labels": pred_lbl,
        }


def run_micro_overfit_v2(
    *,
    model: nn.Module,
    loss_fn: SoftmaxDiceCELossV2,
    fixed_image_batch: torch.Tensor,
    fixed_label_batch: torch.Tensor,
    config: MicroOverfitConfigV2,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Run the opt-in fixed-patch micro-overfit memorization sanity check with
    augmentation disabled, logging post-step ``eval()`` loss and nonempty-target
    Dice so final reported loss, Dice, and prediction strictly correspond to
    the exact same final model state. Non-finite losses and empty histories are
    handled explicitly without raising IndexError.
    """
    if not config.enabled:
        return {
            "skipped": True,
            "reason": "MicroOverfitConfigV2.enabled is False (explicit opt-in).",
            "config": config.to_dict(),
        }

    t0 = time.perf_counter()
    use_amp_eff = bool(config.use_amp and device.type == "cuda")
    x = fixed_image_batch.to(device)
    y = fixed_label_batch.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(config.lr), weight_decay=float(config.weight_decay))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp_eff) if use_amp_eff else None

    history: List[Dict[str, Any]] = []
    all_finite = True
    nonfinite_step: Optional[int] = None
    failure_reason: Optional[str] = None

    # Step 0: pre-update initial eval() state
    init_state = _eval_batch_state_v2(model, loss_fn, x, y, use_amp_eff=use_amp_eff)
    if not init_state["is_finite"]:
        return {
            "skipped": False,
            "note": "Fixed-patch memorization sanity check ONLY (augmentation disabled) — NOT generalization performance.",
            "config": config.to_dict(),
            "all_steps_finite": False,
            "nonfinite_step": 0,
            "failure_reason": "Non-finite initial loss or logits before step 1.",
            "n_steps_completed": 0,
            "final_state_evaluated": False,
            "initial_loss": None,
            "final_loss": None,
            "final_dice_loss": None,
            "final_ce_loss": None,
            "relative_loss_drop": None,
            "initial_nonempty_target_dice": None,
            "final_nonempty_target_dice": None,
            "best_nonempty_target_dice": None,
            "nonempty_target_dice_gain": None,
            "final_per_present_class_dice": {},
            "predeclared_criteria_met": False,
            "history": [],
            "final_pred_labels": None,
            "runtime_seconds": round(time.perf_counter() - t0, 2),
        }

    history.append(
        {
            "step": 0,
            "eval_mode": True,
            "loss": init_state["loss"],
            "dice_loss": init_state["dice_loss"],
            "ce_loss": init_state["ce_loss"],
            "nonempty_target_dice": init_state["nonempty_target_dice"],
            "per_present_class_dice": init_state["per_present_class_dice"],
        }
    )

    last_eval_state: Dict[str, Any] = init_state
    n_steps_completed = 0

    for step in range(1, int(config.n_steps) + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp_eff):
            logits = model(x)
            if not torch.isfinite(logits).all():
                all_finite = False
                nonfinite_step = step
                failure_reason = f"Non-finite training logits at step {step}."
                break
            comp = loss_fn(logits, y, return_components=True)
            loss = comp["loss"]

        if not torch.isfinite(loss):
            all_finite = False
            nonfinite_step = step
            failure_reason = f"Non-finite training loss at step {step}."
            break

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()

        post_state = _eval_batch_state_v2(model, loss_fn, x, y, use_amp_eff=use_amp_eff)
        if not post_state["is_finite"]:
            all_finite = False
            nonfinite_step = step
            failure_reason = f"Non-finite post-step eval logits or loss after step {step}."
            break

        n_steps_completed = step
        last_eval_state = post_state
        history.append(
            {
                "step": step,
                "eval_mode": True,
                "loss": post_state["loss"],
                "dice_loss": post_state["dice_loss"],
                "ce_loss": post_state["ce_loss"],
                "nonempty_target_dice": post_state["nonempty_target_dice"],
                "per_present_class_dice": post_state["per_present_class_dice"],
            }
        )

    if not all_finite or n_steps_completed == 0 or not last_eval_state["is_finite"]:
        return {
            "skipped": False,
            "note": "Fixed-patch memorization sanity check ONLY (augmentation disabled) — NOT generalization performance.",
            "config": config.to_dict(),
            "all_steps_finite": False,
            "nonfinite_step": nonfinite_step,
            "failure_reason": failure_reason or "No completed finite optimization steps.",
            "n_steps_completed": n_steps_completed,
            "final_state_evaluated": False,
            "initial_loss": init_state["loss"],
            "final_loss": None,
            "final_dice_loss": None,
            "final_ce_loss": None,
            "relative_loss_drop": None,
            "initial_nonempty_target_dice": round(float(init_state["nonempty_target_dice"]), 4),
            "final_nonempty_target_dice": None,
            "best_nonempty_target_dice": (
                round(max(float(h["nonempty_target_dice"]) for h in history), 4) if history else None
            ),
            "nonempty_target_dice_gain": None,
            "final_per_present_class_dice": {},
            "predeclared_criteria_met": False,
            "history": history,
            "final_pred_labels": None,
            "runtime_seconds": round(time.perf_counter() - t0, 2),
        }

    init_loss = float(init_state["loss"])
    final_loss = float(last_eval_state["loss"])
    rel_drop = (init_loss - final_loss) / max(init_loss, 1e-12)
    init_dice = float(init_state["nonempty_target_dice"])
    final_dice = float(last_eval_state["nonempty_target_dice"])
    best_dice = max(float(h["nonempty_target_dice"]) for h in history)
    final_dice_gain = final_dice - init_dice

    criteria_met = bool(
        all_finite
        and n_steps_completed == int(config.n_steps)
        and rel_drop >= config.min_relative_loss_drop
        and final_dice_gain >= config.min_nonempty_dice_gain
    )

    return {
        "skipped": False,
        "note": "Fixed-patch memorization sanity check ONLY (augmentation disabled) — NOT generalization performance.",
        "config": config.to_dict(),
        "all_steps_finite": True,
        "nonfinite_step": None,
        "failure_reason": None if criteria_met else "Predeclared micro-overfit loss/Dice thresholds not met.",
        "n_steps_completed": n_steps_completed,
        "final_state_evaluated": True,
        "final_state_eval_mode": True,
        "initial_loss": init_loss,
        "final_loss": final_loss,
        "final_dice_loss": float(last_eval_state["dice_loss"]),
        "final_ce_loss": float(last_eval_state["ce_loss"]),
        "relative_loss_drop": round(rel_drop, 4),
        "initial_nonempty_target_dice": round(init_dice, 4),
        "final_nonempty_target_dice": round(final_dice, 4),
        "best_nonempty_target_dice": round(best_dice, 4),
        "nonempty_target_dice_gain": round(final_dice_gain, 4),
        "final_per_present_class_dice": last_eval_state["per_present_class_dice"],
        "predeclared_criteria_met": criteria_met,
        "history": history,
        "final_pred_labels": last_eval_state["pred_labels"],
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }


def evaluate_smoke_test_acceptance_v2(
    *,
    data_validation_passed: bool,
    single_batch_result: Mapping[str, Any],
    checkpoint_resume_result: Mapping[str, Any],
    sliding_window_result: Mapping[str, Any],
    micro_overfit_result: Mapping[str, Any],
) -> Dict[str, Any]:
    """
    Compute strict overall engineering smoke-test acceptance.

    Rules:
      - Overall status is ``"PASS"`` ONLY when every enabled required check
        passes (including ``micro_overfit`` predeclared criteria whenever
        micro-overfit is enabled).
      - Explicitly skipped optional checks (e.g., ``micro_overfit`` when
        ``enabled=False``) are reported separately under ``skipped_checks``
        and are never conflated with ``passed_checks``.
    """
    sw_stats = sliding_window_result.get("sliding_window_stats", {})
    sw_geo = sliding_window_result.get("native_geometry_verified", {})
    sw_passed = bool(
        sliding_window_result.get("image_only_inference") is True
        and sw_stats.get("eval_mode_enforced") is True
        and int(sw_stats.get("min_voxel_coverage", 0)) >= 1
        and sw_geo.get("matches_input_shape") is True
        and sw_geo.get("matches_input_axcodes") is True
        and float(sw_geo.get("affine_max_diff", 1.0)) <= 1e-5
    )

    checks: Dict[str, Dict[str, Any]] = {
        "data_validation": {
            "status": "PASSED" if bool(data_validation_passed) else "FAILED",
            "required": True,
        },
        "single_batch_check": {
            "status": "PASSED" if (single_batch_result.get("all_passed") is True) else "FAILED",
            "required": True,
        },
        "checkpoint_resume_equivalence": {
            "status": "PASSED" if (checkpoint_resume_result.get("all_passed") is True) else "FAILED",
            "required": True,
            "scope": checkpoint_resume_result.get(
                "verification_scope", "fixed_batch_next_update_and_sampler_epoch_only"
            ),
        },
        "full_volume_sliding_window": {
            "status": "PASSED" if sw_passed else "FAILED",
            "required": True,
        },
    }

    if micro_overfit_result.get("skipped") is True:
        checks["micro_overfit"] = {
            "status": "SKIPPED",
            "required": False,
            "reason": micro_overfit_result.get("reason", "Opt-in check disabled."),
        }
    else:
        mo_ok = bool(
            micro_overfit_result.get("all_steps_finite") is True
            and micro_overfit_result.get("final_state_evaluated") is True
            and micro_overfit_result.get("predeclared_criteria_met") is True
        )
        checks["micro_overfit"] = {
            "status": "PASSED" if mo_ok else "FAILED",
            "required": True,
            "predeclared_criteria_met": bool(micro_overfit_result.get("predeclared_criteria_met")),
            "all_steps_finite": bool(micro_overfit_result.get("all_steps_finite")),
            "failure_reason": micro_overfit_result.get("failure_reason"),
        }

    passed_checks = [k for k, v in checks.items() if v["status"] == "PASSED"]
    failed_checks = [k for k, v in checks.items() if v["status"] == "FAILED"]
    skipped_checks = [k for k, v in checks.items() if v["status"] == "SKIPPED"]
    overall_passed = bool(len(failed_checks) == 0 and len(passed_checks) >= 4)

    return {
        "overall_passed": overall_passed,
        "overall_status": "PASS" if overall_passed else "FAIL",
        "passed_checks": passed_checks,
        "failed_checks": failed_checks,
        "skipped_checks": skipped_checks,
        "checks": checks,
    }


# ══════════════════════════════════════════════════════════════════════════════
# VISUALIZATION HELPERS (PREDICTION vs REFERENCE CLEARLY SEPARATED)
# ══════════════════════════════════════════════════════════════════════════════

def plot_micro_overfit_curves_v2(
    overfit_result: Mapping[str, Any],
    output_path: Path,
) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hist = overfit_result.get("history") or []
    if not hist or overfit_result.get("final_loss") is None or overfit_result.get("initial_loss") is None:
        raise ValueError(
            "Cannot plot micro-overfit curves: history is empty or final/initial loss is non-finite."
        )
    steps = [h["step"] for h in hist]
    losses = [h["loss"] for h in hist]
    d_losses = [h["dice_loss"] for h in hist]
    c_losses = [h["ce_loss"] for h in hist]
    dices = [h["nonempty_target_dice"] for h in hist]
    cfg = overfit_result["config"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=160)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.80, bottom=0.14, wspace=0.25)

    ax1.plot(steps, losses, "-o", color="#2563EB", lw=2.0, ms=4, label="Total (Dice+CE)")
    ax1.plot(steps, d_losses, "--", color="#F97316", lw=1.6, label="Dice loss")
    ax1.plot(steps, c_losses, ":", color="#10B981", lw=1.6, label="CE loss")
    ax1.axhline(
        overfit_result["initial_loss"] * (1.0 - cfg["min_relative_loss_drop"]),
        color="#DC2626", ls="--", lw=1.1,
        label=f"Target loss <= {(1.0 - cfg['min_relative_loss_drop'])*100:.0f}% init",
    )
    ax1.set_xlabel("Optimization Step")
    ax1.set_ylabel("Loss")
    ax1.set_title(
        f"Loss: {overfit_result['initial_loss']:.3f} -> {overfit_result['final_loss']:.3f} "
        f"(drop {overfit_result['relative_loss_drop']*100:.1f}%)",
        fontweight="bold",
    )
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.35, ls="--")

    ax2.plot(steps, dices, "-s", color="#16A34A", lw=2.0, ms=4, label="Mean nonempty-target Dice")
    ax2.axhline(
        min(1.0, overfit_result["initial_nonempty_target_dice"] + cfg["min_nonempty_dice_gain"]),
        color="#DC2626", ls="--", lw=1.1,
        label=f"Target gain >= +{cfg['min_nonempty_dice_gain']:.2f}",
    )
    ax2.set_ylim(-0.02, 1.05)
    ax2.set_xlabel("Optimization Step")
    ax2.set_ylabel("Mean Nonempty-Target Dice")
    ax2.set_title(
        f"Nonempty-Target Dice: {overfit_result['initial_nonempty_target_dice']:.3f} -> "
        f"{overfit_result['final_nonempty_target_dice']:.3f} (best {overfit_result['best_nonempty_target_dice']:.3f})",
        fontweight="bold",
    )
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.35, ls="--")

    fig.suptitle(
        f"Milestone 2C.2 — Fixed Train-Patch Micro-Overfit Sanity Check (NOT Generalization) | "
        f"Criteria Met: {overfit_result['predeclared_criteria_met']}",
        fontsize=11.5, fontweight="bold", y=0.96,
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return str(output_path)


def plot_prediction_vs_reference_v2(
    t1c_3d: np.ndarray,
    ref_labels_3d: np.ndarray,
    pred_labels_3d: np.ndarray,
    output_path: Path,
    *,
    title: str,
    subtitle: str = "",
) -> str:
    """
    Render axial/coronal/sagittal comparison clearly separating
    ROW 1: REFERENCE ANNOTATION (*-seg.nii) vs ROW 2: MODEL PREDICTION (SMOKE TEST).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    from ..analysis.dataset_audit_viz import (
        BRATS_LABELS,
        _compose_5class_overlay,
        _draw_contours,
        _window_mri_volume,
        select_focus_slice_coords,
    )

    bg = _window_mri_volume(t1c_3d)
    x, y, z = select_focus_slice_coords(ref_labels_3d, focus_label=None)

    fig, axes = plt.subplots(2, 3, figsize=(14.5, 9.6), dpi=160, facecolor="#0F172A")
    fig.subplots_adjust(left=0.04, right=0.98, top=0.84, bottom=0.09, wspace=0.07, hspace=0.26)

    views_bg = [bg[:, :, z].T, bg[:, y, :].T, bg[x, :, :].T]
    views_ref = [ref_labels_3d[:, :, z].T, ref_labels_3d[:, y, :].T, ref_labels_3d[x, :, :].T]
    views_pred = [pred_labels_3d[:, :, z].T, pred_labels_3d[:, y, :].T, pred_labels_3d[x, :, :].T]
    vnames = ("Axial", "Coronal", "Sagittal")

    for r, (rlabel, masks) in enumerate(
        (
            ("REFERENCE ANNOTATION (*-seg.nii) — GROUND TRUTH", views_ref),
            ("SMOKE-TEST MODEL PREDICTION — NOT GENERALIZATION", views_pred),
        )
    ):
        for c in range(3):
            ax = axes[r, c]
            ax.set_facecolor("#000000")
            ax.imshow(_compose_5class_overlay(views_bg[c], masks[c], alpha=0.48), origin="lower", interpolation="nearest")
            _draw_contours(ax, masks[c], linewidth=0.85)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#334155")
            ax.set_title(vnames[c], color="#E2E8F0", fontsize=9.5, fontweight="bold", pad=4)
        fig.text(
            0.5, axes[r, 0].get_position().y1 + 0.024,
            f"{rlabel}  |  slice [{x}, {y}, {z}]",
            ha="center", va="bottom",
            color="#38BDF8" if r == 0 else "#FB7185",
            fontsize=10.0, fontweight="bold",
        )

    fig.text(0.5, 0.968, title, ha="center", va="top", color="#FFFFFF", fontsize=12.0, fontweight="bold")
    if subtitle:
        fig.text(0.5, 0.935, subtitle, ha="center", va="top", color="#CBD5E1", fontsize=9.0)

    handles = [
        mpatches.Patch(facecolor=BRATS_LABELS[i]["hex"], edgecolor="#FFFFFF", label=BRATS_LABELS[i]["short"])
        for i in (1, 2, 3, 4)
    ]
    leg = fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=4,
        frameon=True, facecolor="#1E293B", edgecolor="#475569", fontsize=9.0,
    )
    for t in leg.get_texts():
        t.set_color("#F8FAFC")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, facecolor="#0F172A")
    plt.close(fig)
    return str(output_path)
