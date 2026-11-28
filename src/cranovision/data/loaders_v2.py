"""
CranioVision Milestone 2B.2 — Isolated v2 Training & Evaluation Data Loaders,
Deterministic Preprocessing Cache, Patient-Balanced Sampling, Foreground-Aware
Patch Sampling, and Conservative Synchronized Augmentation.

Isolated from legacy ``src/cranovision/data/{dataset.py, transforms.py}``,
``config.py``, legacy splits, checkpoints, and saved results.

Key guarantees:
  1. Uses the approved patient-grouped manifest (``patient_splits.py``),
     canonical 5-class specification (``labels_v2.py``), and fixed
     deterministic preprocessing contract (``preprocessing_v2.py``).
  2. Random patch sampling and augmentation are applied ONLY to ``train``.
     ``val`` and ``test`` always return the complete deterministic preprocessed
     volume (no cropping, no augmentation, ``batch_size=1``).
  3. Deterministic preprocessing is cached separately from stochastic sampling
     and augmentation; cached arrays are never mutated in place.
  4. Patient-balanced stratified sampling gives every training patient equal
     sampling probability regardless of visit count (4–10 visits/patient).
    5. Foreground-aware patch sampling covers all 4 foreground classes
       (NETC=1, SNFH=2, ET=3, RC=4) plus random patches, explicitly handling
       absent classes (renormalized over present classes; clean random fallback
       if all foreground is absent) and tiny lesions (guaranteed anchor
       containment inside the sampled patch before augmentation; this does not
       guarantee preservation after stochastic affine augmentation or imply
       segmentation model accuracy).
  6. Spatial transforms apply identically to image, label, and foreground mask
     (preserving integer labels 0..4 strictly via exact flips/90° rotations or
     nearest-neighbor ``order=0`` affine); intensity transforms apply ONLY to
     image voxels inside the foreground mask.
  7. Every sample is validated to reject invalid labels, non-finite images,
     geometry failures, or any recorded deterministic crop loss.
  8. All random generators (Python ``random``, NumPy, PyTorch, DataLoader
     workers, and per-sample deterministic seeds) are explicitly seeded.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import threading
import uuid
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from scipy import ndimage
from torch.utils.data import DataLoader, Dataset, Sampler

from ..analysis.dataset_audit import parse_case_id
from ..config import OUTPUTS_DIR, RAW_DATA_DIR
from .labels_v2 import (
    FOREGROUND_LABELS_V2,
    LABEL_DEFINITIONS_V2,
    LABEL_SCHEMA_VERSION,
    NUM_CLASSES_V2,
    validate_raw_labels,
)
from .patient_splits import DEFAULT_MANIFEST_PATH, verify_patient_grouped_manifest
from .preprocessing_v2 import (
    DEFAULT_PREPROCESS_CONFIG_V2,
    IMAGE_DTYPE_V2,
    LABEL_DTYPE_V2,
    MODALITY_ORDER_V2,
    PREPROCESSING_VERSION,
    PreprocessConfigV2,
    PreprocessResultV2,
    PreprocessingError,
    build_manifest_case_dicts_v2,
    load_case_v2,
    load_verified_manifest_v2,
    preprocess_loaded_case,
)

LOADERS_V2_VERSION = "cranovision_loaders_v2.0.0"
DEFAULT_CACHE_DIR_V2 = OUTPUTS_DIR / "cache" / "preproc_v2"


class SampleValidationError(PreprocessingError):
    """Raised when a preprocessed or loaded sample fails Milestone 2B.2 integrity checks."""


# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATIONS (IMMUTABLE & SELF-DOCUMENTING)
# ══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class PatchSamplingConfigV2:
    """Configurable foreground-aware + random 3D patch sampling contract."""

    patch_size: Tuple[int, int, int] = (128, 128, 128)
    foreground_prob: float = 0.67
    # Default equal weights across all 4 BraTS-GLI 2024 foreground classes:
    # 1=NETC, 2=SNFH, 3=ET, 4=RC (stored as ordered tuple for hashability)
    class_weights: Tuple[Tuple[int, float], ...] = (
        (1, 0.25),
        (2, 0.25),
        (3, 0.25),
        (4, 0.25),
    )
    # Random jitter around the chosen foreground anchor voxel, clamped to keep
    # the anchor strictly inside the sampled patch.
    center_jitter_fraction: float = 0.25
    # Classes with <= threshold voxels receive tighter interior containment so
    # tiny lesions are not placed on a 1-voxel border of the patch.
    tiny_lesion_voxel_threshold: int = 500
    tiny_lesion_inner_margin_fraction: float = 0.25

    def __post_init__(self) -> None:
        if len(self.patch_size) != 3 or any(int(s) <= 0 for s in self.patch_size):
            raise ValueError(f"patch_size must be 3 positive ints, got {self.patch_size}.")
        if not (0.0 <= float(self.foreground_prob) <= 1.0):
            raise ValueError(f"foreground_prob must be in [0, 1], got {self.foreground_prob}.")
        if not (0.0 <= float(self.center_jitter_fraction) <= 0.5):
            raise ValueError(
                f"center_jitter_fraction must be in [0, 0.5], got {self.center_jitter_fraction}."
            )
        if not (0.0 <= float(self.tiny_lesion_inner_margin_fraction) < 0.5):
            raise ValueError(
                f"tiny_lesion_inner_margin_fraction must be in [0, 0.5), got {self.tiny_lesion_inner_margin_fraction}."
            )
        cw = self.class_weights_dict()
        if set(cw.keys()) != set(FOREGROUND_LABELS_V2):
            raise ValueError(
                f"class_weights must define keys {sorted(FOREGROUND_LABELS_V2)}, got {sorted(cw.keys())}."
            )
        if any(w < 0.0 for w in cw.values()) or sum(cw.values()) <= 0.0:
            raise ValueError(f"class_weights must be non-negative with positive sum, got {cw}.")

    def class_weights_dict(self) -> Dict[int, float]:
        return {int(k): float(v) for k, v in self.class_weights}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "patch_size": list(self.patch_size),
            "foreground_prob": float(self.foreground_prob),
            "class_weights": {
                f"{k}:{LABEL_DEFINITIONS_V2[k].code}": float(v)
                for k, v in self.class_weights
            },
            "center_jitter_fraction": float(self.center_jitter_fraction),
            "tiny_lesion_voxel_threshold": int(self.tiny_lesion_voxel_threshold),
            "tiny_lesion_inner_margin_fraction": float(self.tiny_lesion_inner_margin_fraction),
        }


@dataclass(frozen=True)
class AugmentationConfigV2:
    """
    Conservative 3D augmentation contract (training ONLY).

    Spatial transforms are applied identically to ``image``, ``label``, and
    ``foreground_mask`` (preserving integer labels 0..4 strictly).
    Intensity transforms are applied ONLY to ``image`` inside ``foreground_mask``.
    """

    enabled: bool = True
    # Spatial (synchronized across image, label, foreground_mask)
    flip_prob_per_axis: float = 0.50
    rotate90_xy_prob: float = 0.25
    small_affine_prob: float = 0.20
    max_rotation_deg: float = 10.0
    scale_range: Tuple[float, float] = (0.90, 1.10)
    # Intensity (image-only, strictly inside foreground_mask)
    intensity_scale_prob: float = 0.30
    intensity_scale_range: Tuple[float, float] = (0.90, 1.10)
    intensity_shift_prob: float = 0.30
    intensity_shift_range: Tuple[float, float] = (-0.10, 0.10)
    contrast_prob: float = 0.20
    contrast_range: Tuple[float, float] = (0.85, 1.15)
    gaussian_noise_prob: float = 0.20
    gaussian_noise_std_range: Tuple[float, float] = (0.01, 0.05)

    def __post_init__(self) -> None:
        for name in (
            "flip_prob_per_axis",
            "rotate90_xy_prob",
            "small_affine_prob",
            "intensity_scale_prob",
            "intensity_shift_prob",
            "contrast_prob",
            "gaussian_noise_prob",
        ):
            val = float(getattr(self, name))
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"{name} must be in [0, 1], got {val}.")
        if self.max_rotation_deg < 0.0:
            raise ValueError(f"max_rotation_deg must be >= 0, got {self.max_rotation_deg}.")
        for rname in ("scale_range", "intensity_scale_range", "intensity_shift_range", "contrast_range", "gaussian_noise_std_range"):
            lo, hi = getattr(self, rname)
            if lo > hi:
                raise ValueError(f"{rname} lower bound {lo} > upper bound {hi}.")
        if self.scale_range[0] <= 0.0:
            raise ValueError(f"scale_range must be positive, got {self.scale_range}.")
        if self.gaussian_noise_std_range[0] < 0.0:
            raise ValueError(f"gaussian_noise_std_range must be >= 0, got {self.gaussian_noise_std_range}.")

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in d.items()}


@dataclass(frozen=True)
class PatientBalancedSamplerConfigV2:
    """
    Documented patient-balanced training scan sampler configuration.

    Policy (``patient_uniform_stratified_visits``):
      - Every unique patient in the training partition receives identical
        expected sampling probability ``1 / n_patients``, regardless of how
        many longitudinal visits (4–10) that patient has.
      - Within each epoch, patients are drawn in shuffled full permutations so
        every patient appears ``floor(M / N_p)`` or ``ceil(M / N_p)`` times.
      - Within each selected patient, visits are cycled through in shuffled
        order so every visit of that patient receives equal weight
        ``1 / (n_patients * n_visits_of_patient)``.
    """

    policy: str = "patient_uniform_stratified_visits"
    samples_per_epoch: Optional[int] = None   # None -> len(dataset)
    base_seed: int = 2024

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


DEFAULT_PATCH_SAMPLING_CONFIG_V2 = PatchSamplingConfigV2()
DEFAULT_AUGMENTATION_CONFIG_V2 = AugmentationConfigV2()
DEFAULT_SAMPLER_CONFIG_V2 = PatientBalancedSamplerConfigV2()


def loader_spec_v2(
    *,
    preprocess_config: PreprocessConfigV2 = DEFAULT_PREPROCESS_CONFIG_V2,
    sampling_config: PatchSamplingConfigV2 = DEFAULT_PATCH_SAMPLING_CONFIG_V2,
    aug_config: AugmentationConfigV2 = DEFAULT_AUGMENTATION_CONFIG_V2,
    sampler_config: PatientBalancedSamplerConfigV2 = DEFAULT_SAMPLER_CONFIG_V2,
) -> Dict[str, Any]:
    """Machine- and human-readable contract for Milestone 2B.2 v2 data loading."""
    return {
        "loaders_version": LOADERS_V2_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
        "label_schema_version": LABEL_SCHEMA_VERSION,
        "train_only_stochastic_ops": True,
        "eval_preserves_complete_foreground_volume": True,
        "eval_batch_size_enforced": 1,
        "cache_boundary": (
            "Caches ONLY deterministic preprocessed volumes (image, label, foreground_mask, "
            "transform record). Random patch sampling and augmentation always execute dynamically "
            "outside the cache on every train __getitem__ call."
        ),
        "sample_rejection_rules": [
            "non-finite image voxels (NaN/Inf)",
            "invalid raw labels outside {0, 1, 2, 3, 4}, fractional floats, non-finite, or bool",
            "geometry failures (modality/label shape or affine mismatch, or record shape mismatch)",
            "any recorded deterministic crop loss (total_foreground_voxels_lost > 0)",
        ],
        "patient_balanced_sampler": sampler_config.to_dict(),
        "patch_sampling": sampling_config.to_dict(),
        "augmentation": aug_config.to_dict(),
        "preprocess_config": preprocess_config.to_dict(),
    }


# ══════════════════════════════════════════════════════════════════════════════
# SEEDING UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def seed_everything_v2(seed: int) -> None:
    """Seed Python ``random``, NumPy, and PyTorch CPU/CUDA RNGs deterministically."""
    s = int(seed) % (2**32)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def _derive_seed(*parts: Any) -> int:
    payload = "|".join(str(p) for p in parts).encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest()[:8], 16)


class WorkerInitFnV2:
    """Picklable (Windows spawn-safe) DataLoader worker initializer seeding all RNGs."""

    def __init__(self, base_seed: int) -> None:
        self.base_seed = int(base_seed)

    def __call__(self, worker_id: int) -> None:
        worker_seed = _derive_seed(self.base_seed, "worker", worker_id, torch.initial_seed() % (2**32))
        seed_everything_v2(worker_seed)


def make_worker_init_fn_v2(base_seed: int) -> Callable[[int], None]:
    """Return a picklable deterministic PyTorch DataLoader ``worker_init_fn``."""
    return WorkerInitFnV2(base_seed)


# ══════════════════════════════════════════════════════════════════════════════
# STRICT SAMPLE VALIDATION (REQ 7)
# ══════════════════════════════════════════════════════════════════════════════

def validate_preprocessed_sample_v2(
    image: np.ndarray,
    label: Optional[np.ndarray],
    foreground_mask: np.ndarray,
    record: Mapping[str, Any],
    *,
    case_id: str = "",
    require_label: bool = True,
    reject_crop_loss: bool = True,
) -> None:
    """
    Validate a deterministic preprocessed sample before patch sampling or evaluation.

    Rejects:
      - non-finite image voxels, wrong image shape/channel count/dtype,
      - geometry mismatches between image, label, foreground_mask, and record,
      - invalid label values (via ``labels_v2.validate_raw_labels``),
      - any recorded deterministic crop loss (``total_foreground_voxels_lost > 0``).
    """
    prefix = f"[{case_id}] " if case_id else ""

    if not isinstance(record, Mapping) or "image_pipeline" not in record:
        raise SampleValidationError(f"{prefix}Missing 'image_pipeline' metadata in transform record.")
    if record.get("preprocessing_version") != PREPROCESSING_VERSION:
        raise SampleValidationError(
            f"{prefix}Preprocessing version mismatch: got {record.get('preprocessing_version')!r}, "
            f"expected {PREPROCESSING_VERSION!r}."
        )

    img = np.asarray(image)
    if img.ndim != 4 or img.shape[0] != len(MODALITY_ORDER_V2):
        raise SampleValidationError(
            f"{prefix}Expected preprocessed image shape ({len(MODALITY_ORDER_V2)}, X, Y, Z), got {img.shape}."
        )
    if img.dtype != IMAGE_DTYPE_V2:
        raise SampleValidationError(f"{prefix}Expected image dtype {IMAGE_DTYPE_V2}, got {img.dtype}.")
    if not np.all(np.isfinite(img)):
        n_bad = int(np.count_nonzero(~np.isfinite(img)))
        raise SampleValidationError(f"{prefix}Preprocessed image contains {n_bad} non-finite voxel(s).")

    expected_img_shape = tuple(record["image_pipeline"]["output"]["image_shape"])
    if tuple(img.shape) != expected_img_shape:
        raise SampleValidationError(
            f"{prefix}Image shape {tuple(img.shape)} does not match record shape {expected_img_shape}."
        )

    fg = np.asarray(foreground_mask)
    if fg.ndim != 3 or tuple(fg.shape) != tuple(img.shape[1:]):
        raise SampleValidationError(
            f"{prefix}Foreground mask shape {fg.shape} does not match image spatial shape {img.shape[1:]}."
        )
    if fg.dtype != np.bool_:
        raise SampleValidationError(f"{prefix}Expected bool foreground_mask, got {fg.dtype}.")

    if label is None:
        if require_label:
            raise SampleValidationError(f"{prefix}Reference label is required but missing.")
        return

    lbl = np.asarray(label)
    if lbl.ndim != 4 or lbl.shape[0] != 1 or tuple(lbl.shape[1:]) != tuple(img.shape[1:]):
        raise SampleValidationError(
            f"{prefix}Label shape {lbl.shape} does not match expected {(1,) + tuple(img.shape[1:])}."
        )
    try:
        validate_raw_labels(lbl, context=case_id or "sample")
    except ValueError as exc:
        raise SampleValidationError(f"{prefix}Invalid label values: {exc}") from exc

    lp = record.get("label_pipeline")
    if lp is None:
        raise SampleValidationError(f"{prefix}Label supplied but 'label_pipeline' missing from record.")
    if reject_crop_loss:
        total_lost = int(lp.get("total_foreground_voxels_lost", 0))
        per_class_lost = lp.get("voxels_lost_by_crop", {})
        bad_classes = {k: int(v) for k, v in per_class_lost.items() if int(v) > 0}
        if total_lost > 0 or bad_classes:
            raise SampleValidationError(
                f"{prefix}Recorded deterministic crop loss rejected: total_lost={total_lost}, "
                f"per_class_lost={bad_classes}."
            )


# ══════════════════════════════════════════════════════════════════════════════
# DETERMINISTIC PREPROCESSING CACHE (STOCHASTIC OPS NEVER CACHED)
# ══════════════════════════════════════════════════════════════════════════════

class DeterministicPreprocessCacheV2:
    """
    Caches ONLY deterministic ``preprocessing_v2`` outputs keyed by case ID,
    preprocessing version, config hash, and raw file fingerprints.

    Random patch sampling and augmentation ALWAYS execute dynamically outside
    this cache. Returned arrays are read-only or fresh copies so stochastic
    transforms can never mutate cached data.
    """

    def __init__(
        self,
        *,
        cache_mode: str = "memory",
        cache_dir: Optional[Path] = None,
        preprocess_config: PreprocessConfigV2 = DEFAULT_PREPROCESS_CONFIG_V2,
    ) -> None:
        if cache_mode not in ("none", "memory", "disk"):
            raise ValueError(f"cache_mode must be 'none', 'memory', or 'disk', got {cache_mode!r}.")
        self.cache_mode = cache_mode
        self.cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR_V2
        self.preprocess_config = preprocess_config
        self._config_hash = hashlib.sha256(
            json.dumps(
                {"version": PREPROCESSING_VERSION, "config": preprocess_config.to_dict()},
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()[:16]
        self._memory: Dict[str, PreprocessResultV2] = {}
        self.stats: Dict[str, int] = {"hits": 0, "misses": 0}
        if self.cache_mode == "disk":
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _case_key(self, case_dict: Mapping[str, Any], include_label: bool) -> str:
        fps: List[Any] = [self._config_hash, case_dict["case_id"], bool(include_label)]
        paths = list(case_dict["image"])
        if include_label and case_dict.get("label") is not None:
            paths.append(case_dict["label"])
        for p_str in paths:
            p = Path(p_str)
            st = p.stat()
            fps.append([p.name, int(st.st_size), int(st.st_mtime_ns)])
        digest = hashlib.sha256(
            json.dumps(fps, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:16]
        return f"{case_dict['case_id']}_{digest}"

    def _disk_entry_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.v2.npz"

    def _unique_temp_path(self, key: str) -> Path:
        token = f"{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:12]}"
        return self.cache_dir / f".{key}.{token}.tmp.npz"

    def _read_disk_entry(
        self,
        entry_path: Path,
        *,
        case_id: str,
        include_label: bool,
        reject_crop_loss: bool,
    ) -> PreprocessResultV2:
        with np.load(entry_path, allow_pickle=False) as z:
            if "image" not in z.files or "foreground_mask" not in z.files or "record_json" not in z.files:
                raise SampleValidationError(f"[{case_id}] Incomplete disk cache entry: {entry_path}")
            img = np.array(z["image"], copy=True)
            fg = np.array(z["foreground_mask"], copy=True)
            lbl = np.array(z["label"], copy=True) if "label" in z.files else None
            rec_bytes = np.asarray(z["record_json"], dtype=np.uint8).tobytes()
        rec = json.loads(rec_bytes.decode("utf-8"))
        validate_preprocessed_sample_v2(
            img,
            lbl,
            fg,
            rec,
            case_id=case_id,
            require_label=include_label,
            reject_crop_loss=reject_crop_loss,
        )
        return PreprocessResultV2(image=img, label=lbl, foreground_mask=fg, record=rec)

    def _publish_disk_entry_atomically(
        self,
        key: str,
        res: PreprocessResultV2,
    ) -> Path:
        """
        Write a single self-contained cache archive (arrays + JSON record) to a
        unique temp file, fsync it, and publish it atomically via publish-once
        hardlink (falling back to replace on non-hardlink filesystems).

        Safe under concurrent multi-worker cold-cache writes on both Windows
        and POSIX: concurrent writers never collide on temp filenames, never
        publish partial entries, and never overwrite an entry being read.
        """
        entry_path = self._disk_entry_path(key)
        tmp_path = self._unique_temp_path(key)
        rec_bytes = json.dumps(res.record, sort_keys=True, separators=(",", ":")).encode("utf-8")
        arrays: Dict[str, np.ndarray] = {
            "image": res.image,
            "foreground_mask": res.foreground_mask,
            "record_json": np.frombuffer(rec_bytes, dtype=np.uint8),
        }
        if res.label is not None:
            arrays["label"] = res.label

        try:
            with tmp_path.open("wb") as fh:
                np.savez(fh, **arrays)
                fh.flush()
                os.fsync(fh.fileno())
            try:
                # Publish-once atomic link: fails cleanly with FileExistsError if a
                # peer worker already published the identical deterministic entry,
                # avoiding Windows PermissionError against concurrent readers.
                os.link(tmp_path, entry_path)
            except FileExistsError:
                pass
            except OSError:
                # Fallback for filesystems without hardlink support (e.g., FAT32/exFAT)
                if not entry_path.exists():
                    try:
                        os.replace(tmp_path, entry_path)
                    except (FileExistsError, PermissionError):
                        if not entry_path.exists():
                            raise
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        return entry_path

    def get_or_compute(
        self,
        case_dict: Mapping[str, Any],
        *,
        include_label: bool = True,
        reject_crop_loss: bool = True,
    ) -> PreprocessResultV2:
        case_id = str(case_dict["case_id"])
        key = self._case_key(case_dict, include_label=include_label)

        if self.cache_mode == "memory" and key in self._memory:
            self.stats["hits"] += 1
            cached = self._memory[key]
            validate_preprocessed_sample_v2(
                cached.image,
                cached.label,
                cached.foreground_mask,
                cached.record,
                case_id=case_id,
                require_label=include_label,
                reject_crop_loss=reject_crop_loss,
            )
            return PreprocessResultV2(
                image=cached.image.copy(),
                label=None if cached.label is None else cached.label.copy(),
                foreground_mask=cached.foreground_mask.copy(),
                record=json.loads(json.dumps(cached.record)),
            )

        if self.cache_mode == "disk":
            entry_path = self._disk_entry_path(key)
            if entry_path.exists():
                self.stats["hits"] += 1
                return self._read_disk_entry(
                    entry_path,
                    case_id=case_id,
                    include_label=include_label,
                    reject_crop_loss=reject_crop_loss,
                )

        # Cache miss -> compute deterministic preprocessing from raw NIfTIs
        self.stats["misses"] += 1
        case_paths: Dict[str, Optional[Path]] = {
            mod: Path(p) for mod, p in zip(self.preprocess_config.modality_order, case_dict["image"])
        }
        case_paths["seg"] = Path(case_dict["label"]) if (include_label and case_dict.get("label")) else None
        loaded = load_case_v2(
            case_paths,
            case_id=case_id,
            include_label=include_label,
            modality_order=self.preprocess_config.modality_order,
        )
        res = preprocess_loaded_case(loaded, include_label=include_label, config=self.preprocess_config)
        validate_preprocessed_sample_v2(
            res.image,
            res.label,
            res.foreground_mask,
            res.record,
            case_id=case_id,
            require_label=include_label,
            reject_crop_loss=reject_crop_loss,
        )

        if self.cache_mode == "memory":
            self._memory[key] = PreprocessResultV2(
                image=res.image.copy(),
                label=None if res.label is None else res.label.copy(),
                foreground_mask=res.foreground_mask.copy(),
                record=json.loads(json.dumps(res.record)),
            )
        elif self.cache_mode == "disk":
            self._publish_disk_entry_atomically(key, res)

        return res


# ══════════════════════════════════════════════════════════════════════════════
# PATIENT-BALANCED SCAN SAMPLER (REQ 4)
# ══════════════════════════════════════════════════════════════════════════════

class PatientBalancedScanSamplerV2(Sampler[Tuple[int, int]]):
    """
    Deterministic patient-balanced sampler yielding ``(dataset_idx, sample_seed)``
    tuples for training epochs.

    Guarantees that every unique patient in the training partition has equal
    sampling probability ``1 / n_patients`` regardless of longitudinal visit
    count (4–10 visits/patient), and cycles visits evenly within each patient.
    """

    def __init__(
        self,
        case_dicts: Sequence[Mapping[str, Any]],
        config: PatientBalancedSamplerConfigV2 = DEFAULT_SAMPLER_CONFIG_V2,
    ) -> None:
        if len(case_dicts) == 0:
            raise ValueError("Cannot build PatientBalancedScanSamplerV2 from empty case list.")
        self.config = config
        self.n_cases = len(case_dicts)
        self.samples_per_epoch = (
            int(config.samples_per_epoch)
            if config.samples_per_epoch is not None
            else self.n_cases
        )
        if self.samples_per_epoch <= 0:
            raise ValueError(f"samples_per_epoch must be > 0, got {self.samples_per_epoch}.")

        by_pt: Dict[str, List[int]] = defaultdict(list)
        for idx, cd in enumerate(case_dicts):
            by_pt[str(cd["patient_id"])].append(idx)
        self.patient_ids: List[str] = sorted(by_pt.keys())
        self.patient_to_indices: Dict[str, List[int]] = {
            pid: sorted(by_pt[pid]) for pid in self.patient_ids
        }
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def plan_epoch(self, epoch: Optional[int] = None) -> List[Tuple[int, int]]:
        ep = self._epoch if epoch is None else int(epoch)
        rng = np.random.default_rng(_derive_seed(self.config.base_seed, "sampler_epoch", ep))

        # Per-patient visit queues (shuffled without replacement, refilled on depletion)
        visit_queues: Dict[str, List[int]] = {}
        for pid in self.patient_ids:
            idxs = list(self.patient_to_indices[pid])
            rng.shuffle(idxs)
            visit_queues[pid] = idxs

        # Stratified patient sequence: full shuffled permutations of all patients
        chosen_patients: List[str] = []
        while len(chosen_patients) < self.samples_per_epoch:
            perm = list(self.patient_ids)
            rng.shuffle(perm)
            chosen_patients.extend(perm)
        chosen_patients = chosen_patients[: self.samples_per_epoch]

        plan: List[Tuple[int, int]] = []
        for draw_i, pid in enumerate(chosen_patients):
            if not visit_queues[pid]:
                idxs = list(self.patient_to_indices[pid])
                rng.shuffle(idxs)
                visit_queues[pid] = idxs
            ds_idx = visit_queues[pid].pop()
            sample_seed = _derive_seed(self.config.base_seed, "sample", ep, draw_i, ds_idx)
            plan.append((int(ds_idx), int(sample_seed)))
        return plan

    def __iter__(self):
        return iter(self.plan_epoch(self._epoch))

    def __len__(self) -> int:
        return self.samples_per_epoch

    def theoretical_weights(self) -> Dict[str, Any]:
        n_pts = len(self.patient_ids)
        return {
            "policy": self.config.policy,
            "n_patients": n_pts,
            "n_scans": self.n_cases,
            "samples_per_epoch": self.samples_per_epoch,
            "expected_prob_per_patient": 1.0 / n_pts,
            "expected_prob_per_visit_by_visit_count": {
                str(vc): round(1.0 / (n_pts * vc), 6)
                for vc in sorted({len(v) for v in self.patient_to_indices.values()})
            },
        }


# ══════════════════════════════════════════════════════════════════════════════
# FOREGROUND-AWARE & RANDOM PATCH SAMPLING (REQ 3)
# ══════════════════════════════════════════════════════════════════════════════

def _ensure_min_patch_size(
    image: np.ndarray,
    label: np.ndarray,
    foreground_mask: np.ndarray,
    patch_size: Tuple[int, int, int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[int]]:
    """Symmetrically zero-pad only if a custom patch_size exceeds an axis of the volume."""
    vol_shape = image.shape[1:]
    pad_before = []
    pad_after = []
    needs_pad = False
    for vs, ps in zip(vol_shape, patch_size):
        if vs < ps:
            needs_pad = True
            diff = ps - vs
            pb = diff // 2
            pad_before.append(pb)
            pad_after.append(diff - pb)
        else:
            pad_before.append(0)
            pad_after.append(0)
    if not needs_pad:
        return image, label, foreground_mask, [0, 0, 0]
    pad_spec = list(zip(pad_before, pad_after))
    img_p = np.pad(image, [(0, 0)] + pad_spec, mode="constant", constant_values=0.0)
    lbl_p = np.pad(label, [(0, 0)] + pad_spec, mode="constant", constant_values=0)
    fg_p = np.pad(foreground_mask, pad_spec, mode="constant", constant_values=False)
    return img_p, lbl_p, fg_p, pad_before


def _choose_patch_start_containing_anchor(
    anchor: Sequence[int],
    vol_shape: Sequence[int],
    patch_size: Sequence[int],
    rng: np.random.Generator,
    *,
    jitter_fraction: float,
    is_tiny_lesion: bool,
    tiny_inner_margin_fraction: float,
) -> List[int]:
    """
    Choose a valid patch start ``s`` in ``[0, V - P]`` guaranteed to contain
    ``anchor`` inside ``[s, s + P)``.

    For tiny lesions, tightens the allowable window so ``anchor`` lies at least
    ``margin = floor(tiny_inner_margin_fraction * P)`` away from the patch
    edges whenever the volume geometry permits.
    """
    starts: List[int] = []
    for a, v, p in zip(anchor, vol_shape, patch_size):
        # Hard containment bounds: s <= a <= s + p - 1  <=>  a - p + 1 <= s <= a
        hard_lo = max(0, int(a) - int(p) + 1)
        hard_hi = min(int(a), int(v) - int(p))
        if hard_lo > hard_hi:
            # Should never happen when 0 <= a < v and p <= v
            raise RuntimeError(f"Invalid anchor containment bounds: a={a}, v={v}, p={p}.")

        center_s = int(np.clip(int(a) - int(p) // 2, hard_lo, hard_hi))

        if is_tiny_lesion:
            margin = int(np.floor(tiny_inner_margin_fraction * int(p)))
            inner_lo = max(hard_lo, int(a) - (int(p) - 1 - margin))
            inner_hi = min(hard_hi, int(a) - margin)
            if inner_lo <= inner_hi:
                lo, hi = inner_lo, inner_hi
            else:
                # Anchor sits near the outer edge of the full volume; pick closest to center
                lo, hi = hard_lo, hard_hi
            max_jitter = int(round(min(jitter_fraction, 0.5 - tiny_inner_margin_fraction) * int(p)))
        else:
            lo, hi = hard_lo, hard_hi
            max_jitter = int(round(jitter_fraction * int(p)))

        j_lo = max(lo, center_s - max_jitter)
        j_hi = min(hi, center_s + max_jitter)
        if j_lo <= j_hi:
            s = int(rng.integers(j_lo, j_hi + 1))
        else:
            s = int(np.clip(center_s, lo, hi))
        starts.append(s)
    return starts


def sample_patch_v2(
    image: np.ndarray,
    label: np.ndarray,
    foreground_mask: np.ndarray,
    rng: np.random.Generator,
    *,
    config: PatchSamplingConfigV2 = DEFAULT_PATCH_SAMPLING_CONFIG_V2,
    force_mode: Optional[str] = None,
    force_target_class: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Sample one 3D training patch ``(image_patch, label_patch, fg_patch, meta)``.

    ``force_mode`` (``"foreground"`` / ``"random"``) and ``force_target_class``
    (``1..4``) are optional overrides for deterministic visualization & tests.
    """
    img_w, lbl_w, fg_w, extra_pad_before = _ensure_min_patch_size(
        image, label, foreground_mask, config.patch_size
    )
    vol_shape = tuple(int(s) for s in img_w.shape[1:])
    ps = tuple(int(s) for s in config.patch_size)
    lbl3 = lbl_w[0]

    # Exact per-class voxel counts in the full volume (foreground classes 1..4)
    class_counts = {c: int(np.count_nonzero(lbl3 == c)) for c in FOREGROUND_LABELS_V2}
    present_classes = [c for c in FOREGROUND_LABELS_V2 if class_counts[c] > 0]
    absent_classes = [c for c in FOREGROUND_LABELS_V2 if class_counts[c] == 0]

    base_weights = config.class_weights_dict()
    weighted_present = [c for c in present_classes if base_weights[c] > 0.0]

    if force_mode is not None:
        if force_mode not in ("foreground", "random"):
            raise ValueError(f"force_mode must be 'foreground' or 'random', got {force_mode!r}.")
        want_fg = force_mode == "foreground"
    elif force_target_class is not None:
        want_fg = True
    else:
        want_fg = bool(rng.random() < config.foreground_prob)

    mode = "random"
    target_class: Optional[int] = None
    anchor_xyz: Optional[List[int]] = None
    is_tiny_target = False
    fallback_reason: Optional[str] = None
    effective_probs: Dict[str, float] = {}

    if want_fg:
        if force_target_class is not None:
            if force_target_class in present_classes:
                target_class = int(force_target_class)
                effective_probs = {LABEL_DEFINITIONS_V2[target_class].code: 1.0}
            else:
                fallback_reason = f"requested_class_{force_target_class}_absent"
        elif weighted_present:
            w_arr = np.array([base_weights[c] for c in weighted_present], dtype=np.float64)
            probs = w_arr / w_arr.sum()
            effective_probs = {
                LABEL_DEFINITIONS_V2[c].code: round(float(p), 6)
                for c, p in zip(weighted_present, probs)
            }
            target_class = int(rng.choice(weighted_present, p=probs))
        else:
            fallback_reason = "no_foreground_labels_in_scan"

    if target_class is not None:
        mode = "foreground"
        coords = np.argwhere(lbl3 == target_class)
        chosen = coords[int(rng.integers(0, len(coords)))]
        anchor_xyz = [int(chosen[0]), int(chosen[1]), int(chosen[2])]
        is_tiny_target = bool(class_counts[target_class] <= config.tiny_lesion_voxel_threshold)
        starts = _choose_patch_start_containing_anchor(
            anchor_xyz,
            vol_shape,
            ps,
            rng,
            jitter_fraction=config.center_jitter_fraction,
            is_tiny_lesion=is_tiny_target,
            tiny_inner_margin_fraction=config.tiny_lesion_inner_margin_fraction,
        )
    else:
        if want_fg and fallback_reason is not None:
            mode = "random_fallback_no_foreground"
        starts = [int(rng.integers(0, v - p + 1)) for v, p in zip(vol_shape, ps)]

    ends = [s + p for s, p in zip(starts, ps)]
    sl = (slice(starts[0], ends[0]), slice(starts[1], ends[1]), slice(starts[2], ends[2]))
    img_patch = np.ascontiguousarray(img_w[(slice(None),) + sl])
    lbl_patch = np.ascontiguousarray(lbl_w[(slice(None),) + sl])
    fg_patch = np.ascontiguousarray(fg_w[sl])

    patch_counts = {
        LABEL_DEFINITIONS_V2[c].code: int(np.count_nonzero(lbl_patch[0] == c))
        for c in FOREGROUND_LABELS_V2
    }
    anchor_in_patch = (
        None
        if anchor_xyz is None
        else all(starts[i] <= anchor_xyz[i] < ends[i] for i in range(3))
    )

    meta: Dict[str, Any] = {
        "mode": mode,
        "target_class": target_class,
        "target_class_code": None if target_class is None else LABEL_DEFINITIONS_V2[target_class].code,
        "is_tiny_lesion_target": is_tiny_target,
        "fallback_reason": fallback_reason,
        "present_classes_in_scan": [LABEL_DEFINITIONS_V2[c].code for c in present_classes],
        "absent_classes_in_scan": [LABEL_DEFINITIONS_V2[c].code for c in absent_classes],
        "effective_class_probs": effective_probs,
        "anchor_xyz": anchor_xyz,
        "anchor_in_patch": anchor_in_patch,
        "patch_bbox_start": starts,
        "patch_bbox_end_exclusive": ends,
        "patch_size": list(ps),
        "extra_pad_before": extra_pad_before,
        "patch_voxel_counts": patch_counts,
        "patch_has_any_foreground": any(v > 0 for v in patch_counts.values()),
    }
    return img_patch, lbl_patch, fg_patch, meta


# ══════════════════════════════════════════════════════════════════════════════
# CONSERVATIVE SYNCHRONIZED AUGMENTATION (REQ 5)
# ══════════════════════════════════════════════════════════════════════════════

def _rotation_matrix_3d(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = np.deg2rad([rx_deg, ry_deg, rz_deg])
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return Rz @ Ry @ Rx


def augment_patch_v2(
    image: np.ndarray,
    label: np.ndarray,
    foreground_mask: np.ndarray,
    rng: np.random.Generator,
    *,
    config: AugmentationConfigV2 = DEFAULT_AUGMENTATION_CONFIG_V2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Apply conservative training-only augmentation.

    - Spatial transforms apply identically to ``image``, ``label``, and
      ``foreground_mask`` (``order=1`` linear for images, ``order=0``
      nearest-neighbor for labels and mask).
    - Intensity transforms apply ONLY to ``image`` inside ``foreground_mask``;
      ``label`` and background zeros are never modified by intensity ops.
    """
    img = np.array(image, dtype=IMAGE_DTYPE_V2, copy=True)
    lbl = np.array(label, dtype=LABEL_DTYPE_V2, copy=True)
    fg = np.array(foreground_mask, dtype=np.bool_, copy=True)

    meta: Dict[str, Any] = {
        "enabled": bool(config.enabled),
        "flipped_axes": [],
        "rotate90_xy_k": 0,
        "small_affine_applied": False,
        "rotation_deg": [0.0, 0.0, 0.0],
        "scale_factor": 1.0,
        "intensity_scale_applied": False,
        "intensity_shift_applied": False,
        "contrast_applied": False,
        "gaussian_noise_applied": False,
    }
    if not config.enabled:
        return img, lbl, fg, meta

    # ── 1. Synchronized random axis flips (exact index reversal) ─────────────
    for ax in (0, 1, 2):
        if rng.random() < config.flip_prob_per_axis:
            img = np.flip(img, axis=ax + 1)
            lbl = np.flip(lbl, axis=ax + 1)
            fg = np.flip(fg, axis=ax)
            meta["flipped_axes"].append(ax)

    # ── 2. Synchronized in-plane 90° axial rotation (exact when X == Y) ─────
    if img.shape[1] == img.shape[2] and rng.random() < config.rotate90_xy_prob:
        k = int(rng.integers(1, 4))
        img = np.rot90(img, k=k, axes=(1, 2))
        lbl = np.rot90(lbl, k=k, axes=(1, 2))
        fg = np.rot90(fg, k=k, axes=(0, 1))
        meta["rotate90_xy_k"] = k

    img = np.ascontiguousarray(img)
    lbl = np.ascontiguousarray(lbl)
    fg = np.ascontiguousarray(fg)

    # ── 3. Conservative small 3D rotation + isotropic zoom (nearest for lbl) ─
    if rng.random() < config.small_affine_prob and (
        config.max_rotation_deg > 0.0 or config.scale_range[0] != config.scale_range[1]
    ):
        deg = [float(rng.uniform(-config.max_rotation_deg, config.max_rotation_deg)) for _ in range(3)]
        sc = float(rng.uniform(config.scale_range[0], config.scale_range[1]))
        R = _rotation_matrix_3d(*deg)
        # Inverse mapping matrix for ndimage.affine_transform: x_in = M @ (x_out - c) + c
        M = R.T / sc
        center = 0.5 * (np.asarray(img.shape[1:], dtype=np.float64) - 1.0)
        offset = center - M @ center
        shape3 = img.shape[1:]

        img_out = np.empty_like(img)
        for c in range(img.shape[0]):
            img_out[c] = ndimage.affine_transform(
                img[c],
                matrix=M,
                offset=offset,
                output_shape=shape3,
                order=1,
                mode="constant",
                cval=0.0,
                prefilter=False,
            )
        lbl_out = ndimage.affine_transform(
            lbl[0],
            matrix=M,
            offset=offset,
            output_shape=shape3,
            order=0,
            mode="constant",
            cval=0,
            prefilter=False,
        ).astype(LABEL_DTYPE_V2)
        fg_out = ndimage.affine_transform(
            fg.astype(np.uint8),
            matrix=M,
            offset=offset,
            output_shape=shape3,
            order=0,
            mode="constant",
            cval=0,
            prefilter=False,
        ).astype(np.bool_)

        img = img_out
        lbl = lbl_out[None]
        fg = fg_out
        # Keep background strictly 0.0 outside transformed foreground mask
        img[:, ~fg] = 0.0
        meta["small_affine_applied"] = True
        meta["rotation_deg"] = [round(d, 3) for d in deg]
        meta["scale_factor"] = round(sc, 4)

    # ── 4. Image-only intensity transforms (strictly inside foreground_mask) ─
    has_fg = bool(fg.any())
    if has_fg and rng.random() < config.intensity_scale_prob:
        factors = rng.uniform(config.intensity_scale_range[0], config.intensity_scale_range[1], size=img.shape[0])
        for c in range(img.shape[0]):
            img[c][fg] = (img[c][fg] * float(factors[c])).astype(IMAGE_DTYPE_V2)
        meta["intensity_scale_applied"] = True
        meta["intensity_scale_factors"] = [round(float(f), 4) for f in factors]

    if has_fg and rng.random() < config.intensity_shift_prob:
        offsets = rng.uniform(config.intensity_shift_range[0], config.intensity_shift_range[1], size=img.shape[0])
        for c in range(img.shape[0]):
            img[c][fg] = (img[c][fg] + float(offsets[c])).astype(IMAGE_DTYPE_V2)
        meta["intensity_shift_applied"] = True
        meta["intensity_shift_offsets"] = [round(float(o), 4) for o in offsets]

    if has_fg and rng.random() < config.contrast_prob:
        gammas = rng.uniform(config.contrast_range[0], config.contrast_range[1], size=img.shape[0])
        for c in range(img.shape[0]):
            vals = img[c][fg]
            mu = float(vals.mean())
            img[c][fg] = ((vals - mu) * float(gammas[c]) + mu).astype(IMAGE_DTYPE_V2)
        meta["contrast_applied"] = True
        meta["contrast_factors"] = [round(float(g), 4) for g in gammas]

    if has_fg and rng.random() < config.gaussian_noise_prob:
        sigma = float(rng.uniform(config.gaussian_noise_std_range[0], config.gaussian_noise_std_range[1]))
        if sigma > 0.0:
            n_fg = int(fg.sum())
            for c in range(img.shape[0]):
                noise = rng.normal(0.0, sigma, size=n_fg).astype(IMAGE_DTYPE_V2)
                img[c][fg] = (img[c][fg] + noise).astype(IMAGE_DTYPE_V2)
        meta["gaussian_noise_applied"] = True
        meta["gaussian_noise_std"] = round(sigma, 5)

    # Guarantee background outside foreground stays 0.0 and outputs remain valid
    img[:, ~fg] = 0.0
    if not np.all(np.isfinite(img)):
        raise SampleValidationError("Non-finite image values produced after augmentation.")
    validate_raw_labels(lbl, context="augment_patch_v2")
    return img, lbl, fg, meta


# ══════════════════════════════════════════════════════════════════════════════
# PARTITION, FOLD & MANIFEST GUARDS (REQ 2)
# ══════════════════════════════════════════════════════════════════════════════

def _validate_partition_and_fold_metadata(
    case_dicts: Sequence[Mapping[str, Any]],
    *,
    expected_partition: str,
    expected_fold: Optional[int],
    allow_synthetic_override: bool,
    dataset_name: str,
) -> None:
    """
    Guard dataset records against conflicting partition or fold metadata.

    - Rejects any record whose declared ``partition`` conflicts with
      ``expected_partition`` (and rejects missing ``partition`` on production
      paths where ``allow_synthetic_override=False``).
    - Rejects any record whose ``fold`` conflicts with ``expected_fold`` or
      conflicts with other records in the same dataset (mixed folds).
    - Rejects duplicate ``case_id`` entries.
    """
    if expected_partition not in ("train", "val", "test"):
        raise ValueError(f"{dataset_name}: invalid expected_partition={expected_partition!r}.")
    if expected_fold is not None and (isinstance(expected_fold, bool) or not isinstance(expected_fold, int)):
        raise ValueError(f"{dataset_name}: expected_fold must be int or None, got {expected_fold!r}.")

    seen_cases: set[str] = set()
    observed_folds: set[int] = set()
    for cd in case_dicts:
        cid = str(cd.get("case_id", ""))
        if not cid:
            raise ValueError(f"{dataset_name}: case record missing non-empty 'case_id'.")
        if cid in seen_cases:
            raise ValueError(f"{dataset_name}: duplicate case_id {cid!r} in case_dicts.")
        seen_cases.add(cid)

        rec_part = cd.get("partition")
        if rec_part is None:
            if not allow_synthetic_override:
                raise ValueError(
                    f"{dataset_name}: case {cid!r} is missing required 'partition' metadata "
                    f"(expected {expected_partition!r}; pass allow_synthetic_override=True only for synthetic tests)."
                )
        elif rec_part != expected_partition:
            raise ValueError(
                f"{dataset_name}: partition conflict for {cid!r}: record declares "
                f"partition={rec_part!r}, requested partition={expected_partition!r}."
            )

        rec_fold = cd.get("fold")
        if rec_fold is None:
            if expected_fold is not None and not allow_synthetic_override:
                raise ValueError(
                    f"{dataset_name}: case {cid!r} is missing required 'fold' metadata "
                    f"(expected fold={expected_fold})."
                )
        else:
            if isinstance(rec_fold, bool) or not isinstance(rec_fold, int):
                raise ValueError(
                    f"{dataset_name}: case {cid!r} has invalid non-integer fold={rec_fold!r}."
                )
            if expected_fold is not None and rec_fold != expected_fold:
                raise ValueError(
                    f"{dataset_name}: fold conflict for {cid!r}: record declares "
                    f"fold={rec_fold}, requested fold={expected_fold}."
                )
            observed_folds.add(rec_fold)

    if len(observed_folds) > 1:
        raise ValueError(
            f"{dataset_name}: conflicting fold metadata across records: {sorted(observed_folds)}."
        )


def validate_case_dicts_against_manifest_v2(
    case_dicts: Sequence[Mapping[str, Any]],
    manifest: Mapping[str, Any],
    *,
    fold: int,
    partition: str,
) -> None:
    """
    Validate production case records strictly against the approved patient-grouped
    manifest for ``(fold, partition)``.
    """
    if partition not in ("train", "val", "test"):
        raise ValueError(f"Invalid partition {partition!r}; expected 'train', 'val', or 'test'.")
    ver = verify_patient_grouped_manifest(manifest)
    if not ver["all_passed"]:
        raise PreprocessingError(f"Approved manifest failed verification: {ver['errors'][:5]}")

    folds_by_id = {f["fold"]: f for f in manifest["folds"]}
    if isinstance(fold, bool) or not isinstance(fold, int) or fold not in folds_by_id:
        raise ValueError(f"Requested fold {fold!r} not in manifest (available: {sorted(folds_by_id)}).")

    _validate_partition_and_fold_metadata(
        case_dicts,
        expected_partition=partition,
        expected_fold=fold,
        allow_synthetic_override=False,
        dataset_name=f"manifest_guard(fold={fold}, partition={partition})",
    )

    mf = folds_by_id[fold]
    allowed_cases = set(mf[f"{partition}_cases"])
    allowed_patients = set(mf[f"{partition}_patients"])
    for cd in case_dicts:
        cid = str(cd["case_id"])
        pid = str(cd.get("patient_id", ""))
        parsed_pid = parse_case_id(cid)[0]
        if cid not in allowed_cases:
            raise ValueError(
                f"Manifest guard rejected {cid!r}: case does not belong to fold {fold} {partition!r}."
            )
        if pid != parsed_pid or pid not in allowed_patients:
            raise ValueError(
                f"Manifest guard rejected {cid!r}: patient_id={pid!r} does not match "
                f"expected patient {parsed_pid!r} in fold {fold} {partition!r}."
            )


# ══════════════════════════════════════════════════════════════════════════════
# ISOLATED V2 DATASETS & DATALOADERS
# ══════════════════════════════════════════════════════════════════════════════

class TrainDatasetV2(Dataset):
    """
    Training-only dataset applying deterministic preprocessing (cached),
    strict sample validation, foreground-aware/random patch sampling, and
    conservative synchronized augmentation.
    """

    def __init__(
        self,
        case_dicts: Sequence[Mapping[str, Any]],
        *,
        expected_fold: Optional[int] = None,
        manifest: Optional[Mapping[str, Any]] = None,
        allow_synthetic_override: bool = False,
        preprocess_config: PreprocessConfigV2 = DEFAULT_PREPROCESS_CONFIG_V2,
        sampling_config: PatchSamplingConfigV2 = DEFAULT_PATCH_SAMPLING_CONFIG_V2,
        aug_config: AugmentationConfigV2 = DEFAULT_AUGMENTATION_CONFIG_V2,
        cache: Optional[DeterministicPreprocessCacheV2] = None,
        cache_mode: str = "memory",
        cache_dir: Optional[Path] = None,
        base_seed: int = 2024,
        reject_crop_loss: bool = True,
    ) -> None:
        self.case_dicts = [dict(cd) for cd in case_dicts]
        _validate_partition_and_fold_metadata(
            self.case_dicts,
            expected_partition="train",
            expected_fold=expected_fold,
            allow_synthetic_override=allow_synthetic_override,
            dataset_name="TrainDatasetV2",
        )
        if manifest is not None:
            if expected_fold is None:
                raise ValueError("TrainDatasetV2: expected_fold is required when validating against manifest.")
            validate_case_dicts_against_manifest_v2(
                self.case_dicts, manifest, fold=expected_fold, partition="train"
            )
        self.expected_fold = expected_fold
        self.preprocess_config = preprocess_config
        self.sampling_config = sampling_config
        self.aug_config = aug_config
        self.base_seed = int(base_seed)
        self.reject_crop_loss = bool(reject_crop_loss)
        self.cache = (
            cache
            if cache is not None
            else DeterministicPreprocessCacheV2(
                cache_mode=cache_mode,
                cache_dir=cache_dir,
                preprocess_config=preprocess_config,
            )
        )

    def __len__(self) -> int:
        return len(self.case_dicts)

    def __getitem__(self, index: Union[int, Tuple[int, int]]) -> Dict[str, Any]:
        if isinstance(index, tuple):
            case_idx, sample_seed = int(index[0]), int(index[1])
            rng = np.random.default_rng(sample_seed)
        else:
            case_idx = int(index)
            sample_seed = int(np.random.randint(0, 2**31 - 1))
            rng = np.random.default_rng(sample_seed)

        cd = self.case_dicts[case_idx]
        res = self.cache.get_or_compute(
            cd, include_label=True, reject_crop_loss=self.reject_crop_loss
        )
        assert res.label is not None
        img_p, lbl_p, fg_p, samp_meta = sample_patch_v2(
            res.image, res.label, res.foreground_mask, rng, config=self.sampling_config
        )
        img_a, lbl_a, fg_a, aug_meta = augment_patch_v2(
            img_p, lbl_p, fg_p, rng, config=self.aug_config
        )

        return {
            "image": torch.from_numpy(np.ascontiguousarray(img_a)).to(torch.float32),
            "label": torch.from_numpy(np.ascontiguousarray(lbl_a)).to(torch.long),
            "foreground_mask": torch.from_numpy(np.ascontiguousarray(fg_a)).to(torch.bool),
            "case_id": cd["case_id"],
            "patient_id": cd["patient_id"],
            "fold": cd.get("fold"),
            "partition": "train",
            "sample_seed": sample_seed,
            "sampling_meta": samp_meta,
            "aug_meta": aug_meta,
        }


class EvalDatasetV2(Dataset):
    """
    Validation / test dataset returning the COMPLETE deterministic preprocessed
    volume with NO random patch cropping and NO augmentation.

    Enforces partition and fold consistency guards on every record, and validates
    production records against the approved manifest when provided.
    """

    def __init__(
        self,
        case_dicts: Sequence[Mapping[str, Any]],
        *,
        partition: str = "val",
        expected_fold: Optional[int] = None,
        manifest: Optional[Mapping[str, Any]] = None,
        allow_synthetic_override: bool = False,
        include_label: bool = True,
        preprocess_config: PreprocessConfigV2 = DEFAULT_PREPROCESS_CONFIG_V2,
        cache: Optional[DeterministicPreprocessCacheV2] = None,
        cache_mode: str = "memory",
        cache_dir: Optional[Path] = None,
        reject_crop_loss: bool = True,
    ) -> None:
        if partition not in ("val", "test"):
            raise ValueError(f"EvalDatasetV2 partition must be 'val' or 'test', got {partition!r}.")
        self.partition = partition
        self.expected_fold = expected_fold
        self.include_label = bool(include_label)
        self.case_dicts = [dict(cd) for cd in case_dicts]
        _validate_partition_and_fold_metadata(
            self.case_dicts,
            expected_partition=partition,
            expected_fold=expected_fold,
            allow_synthetic_override=allow_synthetic_override,
            dataset_name="EvalDatasetV2",
        )
        if manifest is not None:
            if expected_fold is None:
                raise ValueError("EvalDatasetV2: expected_fold is required when validating against manifest.")
            validate_case_dicts_against_manifest_v2(
                self.case_dicts, manifest, fold=expected_fold, partition=partition
            )
        self.preprocess_config = preprocess_config
        self.reject_crop_loss = bool(reject_crop_loss)
        self.cache = (
            cache
            if cache is not None
            else DeterministicPreprocessCacheV2(
                cache_mode=cache_mode,
                cache_dir=cache_dir,
                preprocess_config=preprocess_config,
            )
        )

    def __len__(self) -> int:
        return len(self.case_dicts)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        cd = self.case_dicts[int(index)]
        res = self.cache.get_or_compute(
            cd,
            include_label=self.include_label,
            reject_crop_loss=self.reject_crop_loss,
        )
        out: Dict[str, Any] = {
            "image": torch.from_numpy(np.ascontiguousarray(res.image)).to(torch.float32),
            "foreground_mask": torch.from_numpy(np.ascontiguousarray(res.foreground_mask)).to(torch.bool),
            "case_id": cd["case_id"],
            "patient_id": cd["patient_id"],
            "fold": cd.get("fold"),
            "partition": self.partition,
            "record": res.record,
        }
        if res.label is not None:
            out["label"] = torch.from_numpy(np.ascontiguousarray(res.label)).to(torch.long)
        return out


def collate_train_batch_v2(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "image": torch.stack([b["image"] for b in batch], dim=0),
        "label": torch.stack([b["label"] for b in batch], dim=0),
        "foreground_mask": torch.stack([b["foreground_mask"] for b in batch], dim=0),
        "case_id": [b["case_id"] for b in batch],
        "patient_id": [b["patient_id"] for b in batch],
        "fold": [b["fold"] for b in batch],
        "partition": [b["partition"] for b in batch],
        "sample_seed": [b["sample_seed"] for b in batch],
        "sampling_meta": [b["sampling_meta"] for b in batch],
        "aug_meta": [b["aug_meta"] for b in batch],
    }


def collate_eval_batch_v2(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    if len(batch) != 1:
        raise ValueError(
            f"EvalDatasetV2 preserves variable full-foreground volumes and requires batch_size=1, got {len(batch)}."
        )
    b = batch[0]
    out: Dict[str, Any] = {
        "image": b["image"].unsqueeze(0),
        "foreground_mask": b["foreground_mask"].unsqueeze(0),
        "case_id": [b["case_id"]],
        "patient_id": [b["patient_id"]],
        "fold": [b["fold"]],
        "partition": [b["partition"]],
        "record": [b["record"]],
    }
    if "label" in b:
        out["label"] = b["label"].unsqueeze(0)
    return out


def build_train_loader_v2(
    *,
    fold: int = 0,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    data_dir: Path = RAW_DATA_DIR,
    batch_size: int = 2,
    num_workers: int = 0,
    pin_memory: bool = False,
    preprocess_config: PreprocessConfigV2 = DEFAULT_PREPROCESS_CONFIG_V2,
    sampling_config: PatchSamplingConfigV2 = DEFAULT_PATCH_SAMPLING_CONFIG_V2,
    aug_config: AugmentationConfigV2 = DEFAULT_AUGMENTATION_CONFIG_V2,
    sampler_config: PatientBalancedSamplerConfigV2 = DEFAULT_SAMPLER_CONFIG_V2,
    cache_mode: str = "disk",
    cache_dir: Optional[Path] = DEFAULT_CACHE_DIR_V2,
    seed: int = 2024,
    case_dicts_override: Optional[Sequence[Mapping[str, Any]]] = None,
    allow_synthetic_override: bool = False,
) -> Tuple[DataLoader, TrainDatasetV2, PatientBalancedScanSamplerV2]:
    """
    Construct the seeded v2 training DataLoader, dataset, and patient-balanced sampler.

    Production records (including subsets passed via ``case_dicts_override``) are
    validated against the approved manifest for ``(fold, "train")``. Synthetic
    fixtures must explicitly opt in via ``allow_synthetic_override=True``.
    """
    manifest: Optional[Dict[str, Any]] = None
    if case_dicts_override is not None:
        case_dicts = [dict(cd) for cd in case_dicts_override]
        if not allow_synthetic_override:
            manifest = load_verified_manifest_v2(manifest_path)
    else:
        if allow_synthetic_override:
            raise ValueError("allow_synthetic_override=True requires case_dicts_override.")
        manifest = load_verified_manifest_v2(manifest_path)
        case_dicts = build_manifest_case_dicts_v2(
            manifest, fold=fold, partition="train", data_dir=data_dir, require_label=True
        )

    eff_sampler_cfg = PatientBalancedSamplerConfigV2(
        policy=sampler_config.policy,
        samples_per_epoch=sampler_config.samples_per_epoch,
        base_seed=int(seed),
    )
    dataset = TrainDatasetV2(
        case_dicts,
        expected_fold=fold,
        manifest=manifest,
        allow_synthetic_override=allow_synthetic_override,
        preprocess_config=preprocess_config,
        sampling_config=sampling_config,
        aug_config=aug_config,
        cache_mode=cache_mode,
        cache_dir=cache_dir,
        base_seed=int(seed),
    )
    sampler = PatientBalancedScanSamplerV2(case_dicts, config=eff_sampler_cfg)
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    loader = DataLoader(
        dataset,
        batch_size=int(batch_size),
        sampler=sampler,
        num_workers=int(num_workers),
        pin_memory=bool(pin_memory),
        collate_fn=collate_train_batch_v2,
        worker_init_fn=make_worker_init_fn_v2(int(seed)),
        generator=gen,
        persistent_workers=False,
    )
    return loader, dataset, sampler


def build_eval_loader_v2(
    *,
    fold: int = 0,
    partition: str = "val",
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    data_dir: Path = RAW_DATA_DIR,
    include_label: bool = True,
    num_workers: int = 0,
    pin_memory: bool = False,
    preprocess_config: PreprocessConfigV2 = DEFAULT_PREPROCESS_CONFIG_V2,
    cache_mode: str = "disk",
    cache_dir: Optional[Path] = DEFAULT_CACHE_DIR_V2,
    seed: int = 2024,
    case_dicts_override: Optional[Sequence[Mapping[str, Any]]] = None,
    allow_synthetic_override: bool = False,
) -> Tuple[DataLoader, EvalDatasetV2]:
    """
    Construct the deterministic full-volume validation or test DataLoader (batch_size=1).

    Production records (including subsets passed via ``case_dicts_override``) are
    validated strictly against the approved manifest for ``(fold, partition)``.
    Synthetic fixtures must explicitly opt in via ``allow_synthetic_override=True``.
    """
    if partition not in ("val", "test"):
        raise ValueError(f"partition must be 'val' or 'test', got {partition!r}.")
    manifest: Optional[Dict[str, Any]] = None
    if case_dicts_override is not None:
        case_dicts = [dict(cd) for cd in case_dicts_override]
        if not allow_synthetic_override:
            manifest = load_verified_manifest_v2(manifest_path)
    else:
        if allow_synthetic_override:
            raise ValueError("allow_synthetic_override=True requires case_dicts_override.")
        manifest = load_verified_manifest_v2(manifest_path)
        case_dicts = build_manifest_case_dicts_v2(
            manifest,
            fold=fold,
            partition=partition,
            data_dir=data_dir,
            require_label=include_label,
        )
    dataset = EvalDatasetV2(
        case_dicts,
        partition=partition,
        expected_fold=fold,
        manifest=manifest,
        allow_synthetic_override=allow_synthetic_override,
        include_label=include_label,
        preprocess_config=preprocess_config,
        cache_mode=cache_mode,
        cache_dir=cache_dir,
    )
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=bool(pin_memory),
        collate_fn=collate_eval_batch_v2,
        worker_init_fn=make_worker_init_fn_v2(int(seed)),
        generator=gen,
        persistent_workers=False,
    )
    return loader, dataset
