"""
CranioVision v2 — Audited MNI152NLin6Asym Registration, QC Gate & Exploratory Atlas Context.

Design principles (aligned with Feature 2 criteria F2-1..F2-4):
1. Edition Parity: Uses TemplateFlow `MNI152NLin6Asym` (1 mm isotropic) canonicalized
   via exact world-coordinate grid reflection (`RAS` -> `LAS`, 0 interpolation error)
   onto the native FSL Harvard-Oxford (`maxprob-thr25-1mm`) grid:
       shape=(182, 218, 182), spacing=(1.0, 1.0, 1.0), axcodes="LAS",
       affine=[[-1, 0, 0, 90], [0, 1, 0, -126], [0, 0, 1, -72], [0, 0, 0, 1]].
   This eliminates the legacy `MNI152NLin6Asym` vs. `MNI152NLin2009cAsym` edition
   mismatch and avoids nearest-neighbor resampling blur of the Harvard-Oxford labels.
2. Explicit Orientation Accounting: Resolves NIfTI `RAS+` (+x = Right) vs.
   ANTs/ITK `LPS+` (+x = Left) explicitly and verifies zero Left/Right inversions
   empirically against Harvard-Oxford lateralized subcortical labels (Left 1..7, 9..11
   vs. Right 12..21).
3. Lesion/Cavity Cost-Function Masking: Excludes dilated foreground `{1, 2, 3, 4}`
   (NETC, SNFH, ET, RC) from the registration similarity metric so postoperative
   resection cavities and mass effect do not induce pathological warping.
4. Independent Alignment QC Gate: Evaluates MRI-to-template alignment on healthy tissue
   (whole-brain Dice, healthy-brain Dice, healthy NCC, healthy MI/NMI, centroid shift,
   L/R consistency, diffeomorphic Jacobian plausibility, and discrete 5-label
   preservation). Any failed case suppresses atlas interpretations automatically.
5. Authoritative Native Volumes & Exploratory Context Only: Native compartment volumes
   (mL) are computed exclusively in native patient space. Atlas overlaps disclose the
   25% maximum-probability threshold and are strictly framed as exploratory anatomical
   context — never validated functional localization or surgical risk estimation.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import ssl
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import ants
import nibabel as nib
import numpy as np
from scipy.ndimage import binary_dilation

from ..config import OUTPUTS_DIR, PROJECT_ROOT
from .download import HO_CORTICAL_LABELS, HO_SUBCORTICAL_LABELS


# ---------------------------------------------------------------------------
# Provenance, Schema & Policy Registries
# ---------------------------------------------------------------------------

CANONICAL_MNI6_SHAPE: Tuple[int, int, int] = (182, 218, 182)
CANONICAL_MNI6_SPACING: Tuple[float, float, float] = (1.0, 1.0, 1.0)
CANONICAL_MNI6_AXCODES: str = "LAS"
CANONICAL_MNI6_AFFINE: np.ndarray = np.array(
    [
        [-1.0, 0.0, 0.0, 90.0],
        [0.0, 1.0, 0.0, -126.0],
        [0.0, 0.0, 1.0, -72.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

TEMPLATEFLOW_MNI6_URLS: Dict[str, str] = {
    "t1_brain": (
        "https://templateflow.s3.amazonaws.com/tpl-MNI152NLin6Asym/"
        "tpl-MNI152NLin6Asym_res-01_desc-brain_T1w.nii.gz"
    ),
    "brain_mask": (
        "https://templateflow.s3.amazonaws.com/tpl-MNI152NLin6Asym/"
        "tpl-MNI152NLin6Asym_res-01_desc-brain_mask.nii.gz"
    ),
}

HO_LEFT_SUBCORTICAL_IDS: Tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 9, 10, 11)
HO_RIGHT_SUBCORTICAL_IDS: Tuple[int, ...] = (12, 13, 14, 15, 16, 17, 18, 19, 20, 21)
HO_MIDLINE_SUBCORTICAL_IDS: Tuple[int, ...] = (8,)  # Brain-Stem

BRATS_5CLASS_LABELS: Dict[int, Dict[str, str]] = {
    0: {"code": "BG", "name": "Background"},
    1: {"code": "NETC", "name": "Non-Enhancing Tumor Core"},
    2: {"code": "SNFH", "name": "Surrounding Non-Enhancing FLAIR Hyperintensity"},
    3: {"code": "ET", "name": "Enhancing Tissue"},
    4: {"code": "RC", "name": "Resection Cavity"},
}

ALLOWED_DISCRETE_LABELS = frozenset({0, 1, 2, 3, 4})

INTERPOLATION_POLICY_V2: Dict[str, str] = {
    "mri": "linear",
    "discrete_mask": "genericLabel",
    "maxprob_atlas": "nearestNeighbor",
    "scalar_heatmap": "linear",
}

ATLAS_PROVENANCE_V2: Dict[str, Any] = {
    "pipeline_version": "registration_v2",
    "template_edition": "MNI152NLin6Asym (FSL / TemplateFlow, 1.0 mm isotropic, skull-stripped T1w)",
    "template_source": "TemplateFlow S3 (tpl-MNI152NLin6Asym_res-01_desc-brain_T1w & brain_mask)",
    "template_license": "CC0 1.0 Universal (TemplateFlow public domain release)",
    "canonical_grid": {
        "shape": list(CANONICAL_MNI6_SHAPE),
        "spacing_mm": list(CANONICAL_MNI6_SPACING),
        "axcodes": CANONICAL_MNI6_AXCODES,
        "affine_ras": CANONICAL_MNI6_AFFINE.tolist(),
        "orientation_note": (
            "TemplateFlow distributes MNI152NLin6Asym in RAS array order with identical "
            "physical world bounds (x in [-91, 90], y in [-126, 91], z in [-72, 109]). "
            "Canonicalizing to LAS via exact world-coordinate axis-0 reflection matches "
            "native FSL Harvard-Oxford voxel-for-voxel with 0.0 interpolation error."
        ),
    },
    "atlas_edition": "FSL Harvard-Oxford Cortical (48) & Subcortical (21) maxprob-thr25-1mm",
    "atlas_probability_threshold_pct": 25,
    "atlas_license": (
        "FSL Academic / Non-Commercial License (University of Oxford FMRIB); "
        "commercial redistribution requires a separate FSL commercial license."
    ),
    "legacy_mismatch_audit": (
        "Legacy registration.py targeted MNI152NLin2009cAsym (193x229x193, RAS) while "
        "nearest-neighbor resampling FSL Harvard-Oxford (native MNI152NLin6Asym, 182x218x182, LAS) "
        "across template editions, stored no inverse transforms or QC metrics, and warped only "
        "binary masks. Legacy atlas_cache artifacts are therefore not reused."
    ),
    "exploratory_disclaimer": (
        "Exploratory anatomical context only. Derived from a 25% maximum-probability "
        "healthy-adult template parcellation (Harvard-Oxford in MNI152NLin6Asym). "
        "NOT validated functional localization, eloquent-cortex mapping, or surgical risk "
        "assessment. Postoperative resection cavities, edema, and mass effect can shift local "
        "gyral/subcortical anatomy relative to healthy template boundaries."
    ),
}

# Explicit per-case registration QC thresholds (Feature 2 F2-2 & F2-4)
QC_THRESHOLDS_V2: Dict[str, Any] = {
    "min_healthy_brain_dice": 0.90,
    "min_healthy_ncc": 0.55,
    "max_brain_centroid_shift_mm": 3.0,
    "min_lr_hemisphere_agreement_pct": 99.0,
    "max_nonpositive_jacobian_pct": 0.5,
    "min_jacobian_det_healthy": 0.05,
    "require_discrete_label_preservation": True,
}

# Standard lobe groupings for cortical Harvard-Oxford labels (1..48)
HO_LOBE_GROUPS: Dict[str, Tuple[int, ...]] = {
    "Frontal Lobe": (1, 3, 4, 5, 6, 7, 25, 26, 27, 28, 33, 41),
    "Temporal Lobe": (8, 9, 10, 11, 12, 13, 14, 15, 16, 34, 35, 37, 38, 44, 45, 46),
    "Parietal Lobe": (17, 18, 19, 20, 21, 31, 43),
    "Occipital Lobe": (22, 23, 24, 32, 36, 39, 40, 47, 48),
    "Insular Cortex": (2,),
    "Cingulate Cortex": (29, 30),
    "Central Operculum": (42,),
}

DEFAULT_FEASIBILITY_DIR = OUTPUTS_DIR / "atlas_registration_feasibility"
DEFAULT_TEMPLATE_DIR = DEFAULT_FEASIBILITY_DIR / "templates"
DEFAULT_CACHE_DIR = DEFAULT_FEASIBILITY_DIR / "cache"
DEFAULT_SPLIT_MANIFEST = (
    PROJECT_ROOT / "data" / "splits" / "brats_gli_2024_5fold_patient_grouped_v1.json"
)
ENV_ATLAS_DIR = os.getenv("CRANIOVISION_ATLAS_DIR")


# ---------------------------------------------------------------------------
# General Helpers & Outer-Test Lock
# ---------------------------------------------------------------------------

def sha256_file(path: Union[str, Path], chunk_size: int = 1 << 20) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def load_fold0_partitions(
    manifest_path: Union[str, Path] = DEFAULT_SPLIT_MANIFEST,
) -> Dict[str, List[str]]:
    """Return Fold 0 train/val/test case lists from the locked split manifest."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    fold0 = manifest["folds"][0]
    return {
        "train_cases": list(fold0["train_cases"]),
        "val_cases": list(fold0["val_cases"]),
        "test_cases": list(fold0["test_cases"]),
    }


def assert_not_outer_test_case(
    case_id: str,
    manifest_path: Union[str, Path] = DEFAULT_SPLIT_MANIFEST,
) -> None:
    """Raise PermissionError if case_id belongs to the locked Fold 0 outer test split."""
    parts = load_fold0_partitions(manifest_path)
    if case_id in set(parts["test_cases"]):
        raise PermissionError(
            f"OUTER-TEST LOCK VIOLATION: '{case_id}' belongs to locked Fold 0 outer test "
            f"(41 scans / 8 patient groups) and must never be accessed during feasibility "
            f"evaluation or development."
        )


# ---------------------------------------------------------------------------
# Orientation Utilities (NIfTI RAS+ vs. ANTs/ITK LPS+)
# ---------------------------------------------------------------------------

def voxels_to_ras_mm(affine: np.ndarray, ijk: np.ndarray) -> np.ndarray:
    """Convert (N, 3) voxel indices to NIfTI RAS+ world coordinates (mm)."""
    ijk_arr = np.asarray(ijk, dtype=np.float64)
    if ijk_arr.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    return nib.affines.apply_affine(np.asarray(affine, dtype=np.float64), ijk_arr)


def ants_voxels_to_lps_mm(ants_img: ants.ANTsImage, ijk: np.ndarray) -> np.ndarray:
    """Convert (N, 3) voxel indices to ANTs/ITK LPS+ world coordinates (mm)."""
    ijk_arr = np.asarray(ijk, dtype=np.float64)
    if ijk_arr.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    origin = np.asarray(ants_img.origin, dtype=np.float64)
    spacing = np.asarray(ants_img.spacing, dtype=np.float64)
    direction = np.asarray(ants_img.direction, dtype=np.float64).reshape(3, 3)
    return (ijk_arr @ (direction * spacing).T) + origin


def lps_to_ras_mm(lps_mm: np.ndarray) -> np.ndarray:
    """Convert LPS+ coordinates (mm) to RAS+ coordinates (mm): (-x, -y, +z)."""
    arr = np.asarray(lps_mm, dtype=np.float64)
    if arr.size == 0:
        return arr.reshape(0, 3)
    out = arr.copy()
    out[..., 0] = -out[..., 0]
    out[..., 1] = -out[..., 1]
    return out


def ras_to_lps_mm(ras_mm: np.ndarray) -> np.ndarray:
    """Convert RAS+ coordinates (mm) to LPS+ coordinates (mm): (-x, -y, +z)."""
    return lps_to_ras_mm(ras_mm)


def classify_hemisphere_ras(ras_mm: np.ndarray) -> Dict[str, float]:
    """Classify RAS+ coordinates into anatomical Left (x < 0), Right (x > 0), Midline (x == 0)."""
    arr = np.asarray(ras_mm, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"left_pct": 0.0, "right_pct": 0.0, "midline_pct": 0.0, "n_voxels": 0}
    x = arr[:, 0]
    n_left = int(np.sum(x < 0.0))
    n_right = int(np.sum(x > 0.0))
    n_mid = int(np.sum(x == 0.0))
    return {
        "left_pct": round(100.0 * n_left / n, 3),
        "right_pct": round(100.0 * n_right / n, 3),
        "midline_pct": round(100.0 * n_mid / n, 3),
        "n_voxels": n,
    }


def classify_hemisphere_lps(lps_mm: np.ndarray) -> Dict[str, float]:
    """Classify ANTs/ITK LPS+ coordinates into anatomical Left (x > 0), Right (x < 0), Midline (x == 0)."""
    return classify_hemisphere_ras(lps_to_ras_mm(lps_mm))


def verify_harvard_oxford_lr_orientation(ho_sub_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Empirically verify Left/Right hemisphere conventions against FSL Harvard-Oxford
    lateralized subcortical labels (Left: 1..7, 9..11; Right: 12..21) in both
    NIfTI RAS+ and ANTs/ITK LPS+.
    """
    ho_sub_path = Path(ho_sub_path)
    nib_img = nib.load(str(ho_sub_path))
    ants_img = ants.image_read(str(ho_sub_path))
    arr = np.rint(np.asarray(nib_img.dataobj)).astype(np.int32)

    left_ijk = np.argwhere(np.isin(arr, HO_LEFT_SUBCORTICAL_IDS))
    right_ijk = np.argwhere(np.isin(arr, HO_RIGHT_SUBCORTICAL_IDS))

    left_ras = voxels_to_ras_mm(nib_img.affine, left_ijk)
    right_ras = voxels_to_ras_mm(nib_img.affine, right_ijk)
    left_lps = ants_voxels_to_lps_mm(ants_img, left_ijk)
    right_lps = ants_voxels_to_lps_mm(ants_img, right_ijk)

    # Verify exact algebraic negation between NIfTI RAS+ and ANTs LPS+
    max_ras_lps_err = float(
        max(
            np.max(np.abs(lps_to_ras_mm(left_lps) - left_ras)),
            np.max(np.abs(lps_to_ras_mm(right_lps) - right_ras)),
        )
    )

    left_ras_in_left_pct = float(100.0 * np.mean(left_ras[:, 0] <= 0.0))
    left_ras_strict_lt0_pct = float(100.0 * np.mean(left_ras[:, 0] < 0.0))
    right_ras_in_right_pct = float(100.0 * np.mean(right_ras[:, 0] >= 0.0))
    right_ras_strict_gt0_pct = float(100.0 * np.mean(right_ras[:, 0] > 0.0))

    lr_verified = (
        max_ras_lps_err < 1e-4
        and float(left_ras[:, 0].mean()) < -20.0
        and float(right_ras[:, 0].mean()) > 20.0
        and float(left_lps[:, 0].mean()) > 20.0
        and float(right_lps[:, 0].mean()) < -20.0
        and left_ras_in_left_pct >= 99.0
        and right_ras_in_right_pct >= 99.0
    )

    return {
        "ho_subcortical_path": str(ho_sub_path),
        "axcodes": "".join(nib.aff2axcodes(nib_img.affine)),
        "shape": list(nib_img.shape),
        "left_n_voxels": int(len(left_ijk)),
        "right_n_voxels": int(len(right_ijk)),
        "ras_left_x_mean_mm": round(float(left_ras[:, 0].mean()), 3),
        "ras_right_x_mean_mm": round(float(right_ras[:, 0].mean()), 3),
        "lps_left_x_mean_mm": round(float(left_lps[:, 0].mean()), 3),
        "lps_right_x_mean_mm": round(float(right_lps[:, 0].mean()), 3),
        "left_in_left_incl_midline_pct": round(left_ras_in_left_pct, 4),
        "left_strict_x_lt0_pct": round(left_ras_strict_lt0_pct, 4),
        "right_in_right_incl_midline_pct": round(right_ras_in_right_pct, 4),
        "right_strict_x_gt0_pct": round(right_ras_strict_gt0_pct, 4),
        "max_ras_lps_conversion_error_mm": round(max_ras_lps_err, 6),
        "lr_verified": bool(lr_verified),
    }


# ---------------------------------------------------------------------------
# Template & Atlas Resolution (MNI152NLin6Asym 1 mm + Harvard-Oxford thr25)
# ---------------------------------------------------------------------------

def _download_url_with_certifi(url: str, dest: Path, timeout: int = 90) -> Path:
    """Download a URL cleanly on Windows using certifi CA bundle (avoids broken truststore)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    ctx = None
    try:
        import certifi

        ctx = ssl.create_default_context(cafile=certifi.where())
    except Exception:
        ctx = ssl.create_default_context()

    req = urllib.request.Request(
        url, headers={"User-Agent": "CranioVision-Atlas-v2/1.0"}
    )
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp, open(
        tmp, "wb"
    ) as f:
        shutil.copyfileobj(resp, f)
    tmp.replace(dest)
    return dest


def _find_harvard_oxford_file(
    filename: str,
    search_dirs: Sequence[Path],
) -> Path:
    for d in search_dirs:
        p = Path(d) / filename
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Harvard-Oxford file '{filename}' not found in any of: "
        f"{[str(d) for d in search_dirs]}"
    )


def resolve_template_and_atlas_paths_v2(
    template_dir: Union[str, Path] = DEFAULT_TEMPLATE_DIR,
    extra_ho_search_dirs: Optional[Sequence[Union[str, Path]]] = None,
    allow_download: bool = True,
) -> Dict[str, Path]:
    """
    Resolve matched MNI152NLin6Asym 1mm template + native FSL Harvard-Oxford thr25 atlases.

    Canonicalizes TemplateFlow `MNI152NLin6Asym` (distributed in RAS array order) to
    exact Harvard-Oxford `LAS` grid (`diff == 0.0` vs axis-0 reflection) so template
    and atlas share identical shape, spacing, orientation, and affine with zero label
    resampling blur. Searches `extra_ho_search_dirs`, `CRANIOVISION_ATLAS_DIR`,
    `template_dir`, and `atlas_data/` (read-only).
    """
    tdir = Path(template_dir)
    tdir.mkdir(parents=True, exist_ok=True)

    ho_search: List[Path] = [
        tdir,
        PROJECT_ROOT / "atlas_data",
    ]
    env_atlas_dir = os.getenv("CRANIOVISION_ATLAS_DIR")
    if env_atlas_dir:
        ho_search.insert(0, Path(env_atlas_dir))
    if extra_ho_search_dirs:
        ho_search = [Path(d) for d in extra_ho_search_dirs] + ho_search

    ho_cort_path = _find_harvard_oxford_file(
        "HarvardOxford-cort-maxprob-thr25-1mm.nii.gz", ho_search
    )
    ho_sub_path = _find_harvard_oxford_file(
        "HarvardOxford-sub-maxprob-thr25-1mm.nii.gz", ho_search
    )

    raw_t1 = tdir / "tpl-MNI152NLin6Asym_res-01_desc-brain_T1w.nii.gz"
    raw_mask = tdir / "tpl-MNI152NLin6Asym_res-01_desc-brain_mask.nii.gz"
    las_t1 = tdir / "tpl-MNI152NLin6Asym_res-01_desc-brain_T1w_LAS.nii.gz"
    las_mask = tdir / "tpl-MNI152NLin6Asym_res-01_desc-brain_mask_LAS.nii.gz"

    if not raw_t1.exists():
        if not allow_download:
            raise FileNotFoundError(f"Missing {raw_t1} and allow_download=False")
        _download_url_with_certifi(TEMPLATEFLOW_MNI6_URLS["t1_brain"], raw_t1)
    if not raw_mask.exists():
        if not allow_download:
            raise FileNotFoundError(f"Missing {raw_mask} and allow_download=False")
        _download_url_with_certifi(TEMPLATEFLOW_MNI6_URLS["brain_mask"], raw_mask)

    # Canonicalize TemplateFlow RAS -> native Harvard-Oxford LAS grid (exact reflection)
    if not las_t1.exists() or not las_mask.exists():
        ho_ref = ants.image_read(str(ho_sub_path))
        t1_raw_img = ants.image_read(str(raw_t1))
        mask_raw_img = ants.image_read(str(raw_mask))

        t1_las_img = ants.resample_image_to_target(
            t1_raw_img, ho_ref, interp_type="linear"
        )
        mask_las_img = ants.resample_image_to_target(
            mask_raw_img, ho_ref, interp_type="nearestNeighbor"
        )

        # Strict verification: world-coordinate resample must equal exact axis-0 flip
        flip_diff = float(
            np.abs(mask_las_img.numpy() - mask_raw_img.numpy()[::-1, :, :]).sum()
        )
        if flip_diff != 0.0:
            raise RuntimeError(
                f"Expected exact axis-0 reflection between TemplateFlow RAS and "
                f"Harvard-Oxford LAS MNI152NLin6Asym grids, got diff={flip_diff}."
            )

        ants.image_write(t1_las_img, str(las_t1))
        ants.image_write(mask_las_img, str(las_mask))

    return {
        "mni6_t1_raw_ras": raw_t1,
        "mni6_mask_raw_ras": raw_mask,
        "mni6_t1_las": las_t1,
        "mni6_mask_las": las_mask,
        "ho_cortical": ho_cort_path,
        "ho_subcortical": ho_sub_path,
    }


# ---------------------------------------------------------------------------
# Cost-Function Masking & Interpolation-Safe Volume Warping
# ---------------------------------------------------------------------------

def build_healthy_brain_registration_mask(
    t1_img: ants.ANTsImage,
    lesion_mask_img: Optional[ants.ANTsImage],
    dilate_voxels: int = 5,
) -> ants.ANTsImage:
    """
    Build a binary moving-space registration mask (=1 on healthy brain, =0 outside
    brain and within dilated foreground lesion/cavity {1, 2, 3, 4}).
    """
    t1_arr = t1_img.numpy().astype(np.float32)
    brain = t1_arr > 0.0
    if lesion_mask_img is not None:
        seg_arr = np.rint(lesion_mask_img.numpy()).astype(np.int16)
        fg = seg_arr > 0
        if fg.any() and dilate_voxels > 0:
            fg = binary_dilation(fg, iterations=int(dilate_voxels))
        healthy = brain & (~fg)
    else:
        healthy = brain
    return t1_img.new_image_like(healthy.astype(np.float32))


def warp_volume_v2(
    moving_img: ants.ANTsImage,
    fixed_img: ants.ANTsImage,
    transformlist: Sequence[str],
    *,
    volume_type: str,
    whichtoinvert: Optional[Sequence[bool]] = None,
) -> ants.ANTsImage:
    """
    Warp a volume using the audited interpolation policy for its volume_type.

    Supported volume_type values:
      - "mri": linear interpolation
      - "discrete_mask": genericLabel interpolation with strict discrete-label assertion
      - "maxprob_atlas": nearestNeighbor interpolation with strict discrete-label assertion
      - "scalar_heatmap": linear interpolation preserving finite non-negative float32 values
    """
    if volume_type not in INTERPOLATION_POLICY_V2:
        raise ValueError(
            f"Unsupported volume_type '{volume_type}'. "
            f"Expected one of {sorted(INTERPOLATION_POLICY_V2.keys())}."
        )
    interpolator = INTERPOLATION_POLICY_V2[volume_type]

    if not transformlist:
        # Identity transform (no resampling needed if grid matches; otherwise resample)
        if (
            moving_img.shape == fixed_img.shape
            and np.allclose(moving_img.origin, fixed_img.origin, atol=1e-3)
            and np.allclose(moving_img.spacing, fixed_img.spacing, atol=1e-3)
            and np.allclose(moving_img.direction, fixed_img.direction, atol=1e-3)
        ):
            warped = moving_img.clone()
        else:
            warped = ants.resample_image_to_target(
                moving_img, fixed_img, interp_type=interpolator
            )
    else:
        kwargs: Dict[str, Any] = {
            "fixed": fixed_img,
            "moving": moving_img,
            "transformlist": list(transformlist),
            "interpolator": interpolator,
        }
        if whichtoinvert is not None:
            kwargs["whichtoinvert"] = list(whichtoinvert)
        warped = ants.apply_transforms(**kwargs)

    if volume_type in ("discrete_mask", "maxprob_atlas"):
        in_labels = set(np.unique(np.rint(moving_img.numpy()).astype(np.int32)).tolist())
        out_arr = np.rint(warped.numpy()).astype(np.int32)
        out_labels = set(np.unique(out_arr).tolist())
        invented = out_labels - in_labels - {0}
        if invented:
            raise ValueError(
                f"Discrete label integrity failure for {volume_type}: "
                f"invented labels {sorted(invented)} not in input {sorted(in_labels)}."
            )
        if volume_type == "discrete_mask":
            invalid = out_labels - set(ALLOWED_DISCRETE_LABELS)
            if invalid:
                raise ValueError(
                    f"Unexpected BraTS discrete labels {sorted(invalid)} after warping."
                )
        warped = warped.new_image_like(out_arr.astype(np.float32))
    elif volume_type == "scalar_heatmap":
        arr = np.nan_to_num(warped.numpy().astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        arr = np.clip(arr, 0.0, None)
        warped = warped.new_image_like(arr)

    return warped


# ---------------------------------------------------------------------------
# Independent Alignment Quality-Control Evaluator
# ---------------------------------------------------------------------------

def _mutual_information_64(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    """Compute Mutual Information (MI, nats) and Normalized MI (NMI) on 64-bin joint histogram."""
    if a.size < 100 or b.size < 100:
        return 0.0, 0.0
    h2d, _, _ = np.histogram2d(a, b, bins=64)
    total = float(h2d.sum())
    if total <= 0.0:
        return 0.0, 0.0
    pxy = h2d / total
    px = pxy.sum(axis=1)
    py = pxy.sum(axis=0)
    hx = float(-np.sum(px[px > 0] * np.log(px[px > 0])))
    hy = float(-np.sum(py[py > 0] * np.log(py[py > 0])))
    hxy = float(-np.sum(pxy[pxy > 0] * np.log(pxy[pxy > 0])))
    mi = max(0.0, hx + hy - hxy)
    nmi = (hx + hy) / hxy if hxy > 0 else 0.0
    return float(mi), float(nmi)


def _compute_compartment_volumes_ml(
    mask_arr: np.ndarray,
    voxel_volume_mm3: float = 1.0,
) -> Dict[str, float]:
    """Compute exact volumes (mL) for the 4 BraTS compartments plus TC, WT, and FG."""
    m = np.rint(mask_arr).astype(np.int16)
    scale = float(voxel_volume_mm3) / 1000.0
    netc = float(np.sum(m == 1)) * scale
    snfh = float(np.sum(m == 2)) * scale
    et = float(np.sum(m == 3)) * scale
    rc = float(np.sum(m == 4)) * scale
    return {
        "NETC": round(netc, 4),
        "SNFH": round(snfh, 4),
        "ET": round(et, 4),
        "RC": round(rc, 4),
        "TC": round(netc + et, 4),
        "WT": round(netc + snfh + et, 4),
        "FG": round(netc + snfh + et + rc, 4),
    }


def evaluate_registration_qc_v2(
    *,
    warped_t1_img: ants.ANTsImage,
    template_t1_img: ants.ANTsImage,
    template_brain_mask_img: ants.ANTsImage,
    ho_subcortical_img: ants.ANTsImage,
    native_t1_img: Optional[ants.ANTsImage] = None,
    native_mask_img: Optional[ants.ANTsImage] = None,
    warped_mask_img: Optional[ants.ANTsImage] = None,
    fwd_warp_path: Optional[Union[str, Path]] = None,
    require_deformation_field: bool = False,
    inverse_ho_subcortical_img: Optional[ants.ANTsImage] = None,
    thresholds: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Evaluate registration alignment using checks INDEPENDENT of model segmentation accuracy:
      1. Whole-brain & healthy-brain mask Dice against matched MNI152NLin6Asym brain mask
      2. Healthy-brain T1 NCC, MI, and NMI against MNI152NLin6Asym T1w template
      3. Brain centroid shift (mm)
      4. Left/Right hemisphere consistency against Harvard-Oxford lateralized subcortical labels
         (and native vs. warped lesion hemisphere consistency when a mask is present)
      5. Diffeomorphic plausibility via Jacobian determinant (`min`, `p01`, `p99`, `% <= 0`)
      6. Discrete 5-label preservation (`{0..4}`, zero invented labels) + native volume drift tracking
    """
    th = dict(QC_THRESHOLDS_V2)
    if thresholds:
        th.update(thresholds)

    wt1 = warped_t1_img.numpy().astype(np.float32)
    tt1 = template_t1_img.numpy().astype(np.float32)
    tmask = template_brain_mask_img.numpy() > 0.5
    pbrain = wt1 > 1e-3

    # Whole-brain Dice
    whole_brain_dice = float(
        2.0 * np.sum(pbrain & tmask) / max(int(pbrain.sum() + tmask.sum()), 1)
    )

    # Healthy-brain masks (exclude warped foreground lesion/cavity from both sides)
    if warped_mask_img is not None:
        wseg = np.rint(warped_mask_img.numpy()).astype(np.int16)
        w_lesion = wseg > 0
    else:
        wseg = None
        w_lesion = np.zeros_like(tmask, dtype=bool)

    p_healthy = pbrain & (~w_lesion)
    t_healthy = tmask & (~w_lesion)
    healthy_brain_dice = float(
        2.0 * np.sum(p_healthy & t_healthy) / max(int(p_healthy.sum() + t_healthy.sum()), 1)
    )

    # Healthy-tissue NCC and MI/NMI
    inter = p_healthy & t_healthy
    if int(inter.sum()) > 100:
        a = wt1[inter]
        b = tt1[inter]
        healthy_ncc = float(np.corrcoef(a, b)[0, 1])
        healthy_mi, healthy_nmi = _mutual_information_64(a, b)
    else:
        healthy_ncc, healthy_mi, healthy_nmi = 0.0, 0.0, 0.0

    # Brain centroid shift (mm, using ANTs LPS physical coordinates)
    p_ijk = np.argwhere(pbrain)
    t_ijk = np.argwhere(tmask)
    if len(p_ijk) > 0 and len(t_ijk) > 0:
        p_cent_mm = ants_voxels_to_lps_mm(warped_t1_img, p_ijk).mean(axis=0)
        t_cent_mm = ants_voxels_to_lps_mm(template_brain_mask_img, t_ijk).mean(axis=0)
        centroid_shift_mm = float(np.linalg.norm(p_cent_mm - t_cent_mm))
    else:
        centroid_shift_mm = float("inf")

    # Left/Right hemisphere consistency check:
    # (a) Template-space Harvard-Oxford subcortical L/R vs LPS coordinates
    ho_sub_arr = np.rint(ho_subcortical_img.numpy()).astype(np.int32)
    l_ijk = np.argwhere(np.isin(ho_sub_arr, HO_LEFT_SUBCORTICAL_IDS))
    r_ijk = np.argwhere(np.isin(ho_sub_arr, HO_RIGHT_SUBCORTICAL_IDS))
    l_ras = lps_to_ras_mm(ants_voxels_to_lps_mm(ho_subcortical_img, l_ijk))
    r_ras = lps_to_ras_mm(ants_voxels_to_lps_mm(ho_subcortical_img, r_ijk))
    template_ho_lr_pct = float(
        100.0
        * (np.sum(l_ras[:, 0] <= 0.0) + np.sum(r_ras[:, 0] >= 0.0))
        / max(len(l_ras) + len(r_ras), 1)
    )

    # (b) If inverse-warped HO subcortical in native patient space is available, verify
    # that Left/Right hemispheres map without inversion into patient LPS coordinates!
    inverse_ho_lr_pct: Optional[float] = None
    if inverse_ho_subcortical_img is not None:
        inv_arr = np.rint(inverse_ho_subcortical_img.numpy()).astype(np.int32)
        il_ijk = np.argwhere(np.isin(inv_arr, HO_LEFT_SUBCORTICAL_IDS))
        ir_ijk = np.argwhere(np.isin(inv_arr, HO_RIGHT_SUBCORTICAL_IDS))
        if len(il_ijk) > 0 and len(ir_ijk) > 0:
            il_ras = lps_to_ras_mm(ants_voxels_to_lps_mm(inverse_ho_subcortical_img, il_ijk))
            ir_ras = lps_to_ras_mm(ants_voxels_to_lps_mm(inverse_ho_subcortical_img, ir_ijk))
            # Check mean x signs and contralateral fraction relative to patient brain midline
            if native_t1_img is not None:
                nb_ijk = np.argwhere(native_t1_img.numpy() > 0)
                mid_x = float(
                    lps_to_ras_mm(ants_voxels_to_lps_mm(native_t1_img, nb_ijk))[:, 0].mean()
                )
            else:
                mid_x = 0.0
            inverse_ho_lr_pct = float(
                100.0
                * (np.sum(il_ras[:, 0] <= mid_x + 2.0) + np.sum(ir_ras[:, 0] >= mid_x - 2.0))
                / max(len(il_ras) + len(ir_ras), 1)
            )

    # (c) Native vs. warped lesion lateralization parity check (detects silent L/R flip!)
    lesion_lr_flip = False
    native_lesion_ras_x: Optional[float] = None
    warped_lesion_ras_x: Optional[float] = None
    if native_mask_img is not None and warped_mask_img is not None:
        n_fg_ijk = np.argwhere(np.rint(native_mask_img.numpy()).astype(np.int16) > 0)
        w_fg_ijk = np.argwhere(wseg > 0)
        if len(n_fg_ijk) > 0 and len(w_fg_ijk) > 0:
            native_lesion_ras_x = float(
                lps_to_ras_mm(ants_voxels_to_lps_mm(native_mask_img, n_fg_ijk))[:, 0].mean()
            )
            warped_lesion_ras_x = float(
                lps_to_ras_mm(ants_voxels_to_lps_mm(warped_mask_img, w_fg_ijk))[:, 0].mean()
            )
            # Flag a flip if lesion centroid is clearly lateralized (>5mm from midline) and flips sign
            if abs(native_lesion_ras_x) > 5.0 and (
                np.sign(native_lesion_ras_x) != np.sign(warped_lesion_ras_x)
            ):
                lesion_lr_flip = True

    lr_agreement_pct = template_ho_lr_pct
    if inverse_ho_lr_pct is not None:
        lr_agreement_pct = min(lr_agreement_pct, inverse_ho_lr_pct)
    if lesion_lr_flip:
        lr_agreement_pct = 0.0

    # Jacobian determinant plausibility check (for nonlinear warps)
    jacobian_stats: Optional[Dict[str, float]] = None
    if fwd_warp_path is not None and Path(fwd_warp_path).exists() and Path(fwd_warp_path).stat().st_size > 0:
        jac_img = ants.create_jacobian_determinant_image(
            template_t1_img, str(fwd_warp_path), do_log=False
        )
        jac_arr = jac_img.numpy().astype(np.float64)
        j_healthy = jac_arr[t_healthy]
        j_whole = jac_arr[tmask]
        jacobian_stats = {
            "min_det_j_healthy": round(float(np.min(j_healthy)), 4),
            "p01_det_j_healthy": round(float(np.percentile(j_healthy, 1)), 4),
            "p50_det_j_healthy": round(float(np.percentile(j_healthy, 50)), 4),
            "p99_det_j_healthy": round(float(np.percentile(j_healthy, 99)), 4),
            "max_det_j_healthy": round(float(np.max(j_healthy)), 4),
            "pct_nonpositive_healthy": round(float(100.0 * np.mean(j_healthy <= 0.0)), 6),
            "pct_nonpositive_whole_brain": round(float(100.0 * np.mean(j_whole <= 0.0)), 6),
        }

    # Discrete 5-label preservation + native vs warped volume drift
    discrete_labels_preserved = True
    native_unique_labels: List[int] = []
    warped_unique_labels: List[int] = []
    native_volumes_ml: Optional[Dict[str, float]] = None
    warped_volumes_ml: Optional[Dict[str, float]] = None
    if native_mask_img is not None and warped_mask_img is not None:
        n_arr = np.rint(native_mask_img.numpy()).astype(np.int16)
        native_unique_labels = sorted(np.unique(n_arr).tolist())
        warped_unique_labels = sorted(np.unique(wseg).tolist())
        invented = set(warped_unique_labels) - set(native_unique_labels) - {0}
        invalid = set(warped_unique_labels) - set(ALLOWED_DISCRETE_LABELS)
        discrete_labels_preserved = (len(invented) == 0) and (len(invalid) == 0)
        n_vox_vol = float(np.prod(native_mask_img.spacing))
        w_vox_vol = float(np.prod(warped_mask_img.spacing))
        native_volumes_ml = _compute_compartment_volumes_ml(n_arr, n_vox_vol)
        warped_volumes_ml = _compute_compartment_volumes_ml(wseg, w_vox_vol)

    # Evaluate explicit pass/fail rules
    failure_reasons: List[str] = []
    required_metrics = {
        "whole_brain_dice": whole_brain_dice,
        "healthy_brain_dice": healthy_brain_dice,
        "healthy_ncc": healthy_ncc,
        "healthy_mi": healthy_mi,
        "healthy_nmi": healthy_nmi,
        "brain_centroid_shift_mm": centroid_shift_mm,
        "lr_hemisphere_agreement_pct": lr_agreement_pct,
    }
    if jacobian_stats is not None:
        required_metrics.update(jacobian_stats)
    for name, value in required_metrics.items():
        if not np.isfinite(value):
            failure_reasons.append(f"nonfinite_registration_metric: {name}")
    if (fwd_warp_path is not None or require_deformation_field) and jacobian_stats is None:
        failure_reasons.append("required_deformation_field_missing_or_empty")
    if healthy_brain_dice < float(th["min_healthy_brain_dice"]):
        failure_reasons.append(
            f"healthy_brain_dice={healthy_brain_dice:.4f} < {th['min_healthy_brain_dice']:.2f}"
        )
    if healthy_ncc < float(th["min_healthy_ncc"]):
        failure_reasons.append(
            f"healthy_ncc={healthy_ncc:.4f} < {th['min_healthy_ncc']:.2f}"
        )
    if centroid_shift_mm > float(th["max_brain_centroid_shift_mm"]):
        failure_reasons.append(
            f"brain_centroid_shift_mm={centroid_shift_mm:.2f} > {th['max_brain_centroid_shift_mm']:.2f}"
        )
    if lesion_lr_flip or lr_agreement_pct < float(th["min_lr_hemisphere_agreement_pct"]):
        failure_reasons.append(
            f"lr_hemisphere_agreement_pct={lr_agreement_pct:.2f}% < "
            f"{th['min_lr_hemisphere_agreement_pct']:.1f}% (lesion_lr_flip={lesion_lr_flip})"
        )
    if jacobian_stats is not None:
        if jacobian_stats["pct_nonpositive_healthy"] >= float(th["max_nonpositive_jacobian_pct"]):
            failure_reasons.append(
                f"jacobian_nonpositive_healthy={jacobian_stats['pct_nonpositive_healthy']:.4f}% >= "
                f"{th['max_nonpositive_jacobian_pct']}%"
            )
        if jacobian_stats["min_det_j_healthy"] < float(th["min_jacobian_det_healthy"]):
            failure_reasons.append(
                f"min_det_j_healthy={jacobian_stats['min_det_j_healthy']:.4f} < "
                f"{th['min_jacobian_det_healthy']:.2f}"
            )
    if th.get("require_discrete_label_preservation", True) and not discrete_labels_preserved:
        failure_reasons.append(
            f"discrete_labels_not_preserved (native={native_unique_labels}, warped={warped_unique_labels})"
        )

    qc_passed = len(failure_reasons) == 0

    result = {
        "gate_version": 2,
        "qc_passed": qc_passed,
        "status": "passed" if qc_passed else "failed",
        "suppress_atlas_interpretation": not qc_passed,
        "failure_reasons": failure_reasons,
        "thresholds_applied": th,
        "metrics": {
            "whole_brain_dice": round(whole_brain_dice, 4),
            "healthy_brain_dice": round(healthy_brain_dice, 4),
            "healthy_ncc": round(healthy_ncc, 4),
            "healthy_mi": round(healthy_mi, 4),
            "healthy_nmi": round(healthy_nmi, 4),
            "brain_centroid_shift_mm": round(centroid_shift_mm, 3),
            "template_ho_lr_agreement_pct": round(template_ho_lr_pct, 4),
            "inverse_ho_lr_agreement_pct": (
                round(inverse_ho_lr_pct, 4) if inverse_ho_lr_pct is not None else None
            ),
            "lr_hemisphere_agreement_pct": round(lr_agreement_pct, 4),
            "lesion_lr_flip": lesion_lr_flip,
            "native_lesion_ras_x_mm": (
                round(native_lesion_ras_x, 2) if native_lesion_ras_x is not None else None
            ),
            "warped_lesion_ras_x_mm": (
                round(warped_lesion_ras_x, 2) if warped_lesion_ras_x is not None else None
            ),
            "jacobian": jacobian_stats,
            "discrete_labels_preserved": discrete_labels_preserved,
            "native_unique_labels": native_unique_labels,
            "warped_unique_labels": warped_unique_labels,
            "native_volumes_ml": native_volumes_ml,
            "warped_volumes_ml": warped_volumes_ml,
        },
    }
    # Preserve failure reasons while keeping failed QC responses valid JSON.
    numeric_sections = [result["metrics"]]
    if jacobian_stats is not None:
        numeric_sections.append(jacobian_stats)
    for section in numeric_sections:
        for name, value in section.items():
            if isinstance(value, float) and not np.isfinite(value):
                section[name] = None
    return result


# ---------------------------------------------------------------------------
# Registration Driver & Deterministic Cache
# ---------------------------------------------------------------------------

def _method_to_ants_type(method: str) -> Optional[str]:
    m = method.lower()
    if m == "identity":
        return None
    if m == "rigid":
        return "Rigid"
    if m == "affine":
        return "Affine"
    if m in ("syn_masked", "syn"):
        return "SyN"
    if m in ("synra_masked", "synra"):
        return "SyNRA"
    raise ValueError(
        f"Unknown registration method '{method}'. "
        f"Expected one of: identity, rigid, affine, syn_masked, synra_masked."
    )


def register_patient_to_mni_v2(
    case_id: str,
    t1_path: Union[str, Path],
    lesion_mask_path: Optional[Union[str, Path]] = None,
    *,
    method: str = "syn_masked",
    dilate_voxels: int = 5,
    cache_dir: Union[str, Path] = DEFAULT_CACHE_DIR,
    template_dir: Union[str, Path] = DEFAULT_TEMPLATE_DIR,
    use_cache: bool = True,
    enforce_outer_test_lock: bool = True,
    random_seed: int = 42,
    qc_thresholds: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Register a patient's native T1n MRI to matched MNI152NLin6Asym (1mm LAS), store both
    forward & inverse transforms, warp 5-class masks with `genericLabel`, inverse-warp
    Harvard-Oxford atlases to patient native space with `nearestNeighbor`, and run the
    independent QC gate (`evaluate_registration_qc_v2`).
    """
    if enforce_outer_test_lock:
        assert_not_outer_test_case(case_id)

    t1_path = Path(t1_path)
    lesion_path = Path(lesion_mask_path) if lesion_mask_path is not None else None
    t1_sha = sha256_file(t1_path)
    lesion_sha = sha256_file(lesion_path) if lesion_path is not None else None

    case_cache = Path(cache_dir) / case_id / method.lower()
    meta_path = case_cache / "metadata.json"

    paths = resolve_template_and_atlas_paths_v2(template_dir=template_dir)

    if use_cache and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            meta.get("pipeline_version") == "registration_v2"
            and meta.get("qc", {}).get("gate_version") == 2
            and meta.get("method") == method.lower()
            and meta.get("t1_sha256") == t1_sha
            and meta.get("lesion_mask_sha256") == lesion_sha
            and (case_cache / "warped_t1.nii.gz").exists()
            and (case_cache / "ho_cortical_in_patient_native.nii.gz").exists()
            and (case_cache / "ho_subcortical_in_patient_native.nii.gz").exists()
        ):
            return {
                "case_id": case_id,
                "method": method.lower(),
                "from_cache": True,
                "cache_dir": str(case_cache),
                "paths": meta["artifact_paths"],
                "qc": meta["qc"],
                "metadata": meta,
            }

    case_cache.mkdir(parents=True, exist_ok=True)
    fixed_t1 = ants.image_read(str(paths["mni6_t1_las"]))
    fixed_mask = ants.image_read(str(paths["mni6_mask_las"]))
    ho_cort = ants.image_read(str(paths["ho_cortical"]))
    ho_sub = ants.image_read(str(paths["ho_subcortical"]))

    moving_t1 = ants.image_read(str(t1_path))
    moving_seg = ants.image_read(str(lesion_path)) if lesion_path is not None else None

    ants_type = _method_to_ants_type(method)
    use_cost_mask = lesion_path is not None and method.lower() != "identity"
    reg_mask = (
        build_healthy_brain_registration_mask(
            moving_t1, moving_seg, dilate_voxels=dilate_voxels
        )
        if use_cost_mask
        else None
    )

    t0 = time.perf_counter()
    fwd_paths: List[str] = []
    inv_paths: List[str] = []
    inv_whichtoinvert: List[bool] = []
    fwd_warp_saved: Optional[Path] = None
    inv_warp_saved: Optional[Path] = None
    affine_saved: Optional[Path] = None

    if ants_type is None:
        # Identity baseline: direct grid comparison without transform
        warped_t1 = warp_volume_v2(moving_t1, fixed_t1, [], volume_type="mri")
        warped_seg = (
            warp_volume_v2(moving_seg, fixed_t1, [], volume_type="discrete_mask")
            if moving_seg is not None
            else None
        )
        inv_ho_cort = warp_volume_v2(ho_cort, moving_t1, [], volume_type="maxprob_atlas")
        inv_ho_sub = warp_volume_v2(ho_sub, moving_t1, [], volume_type="maxprob_atlas")
    else:
        reg_kwargs: Dict[str, Any] = {
            "fixed": fixed_t1,
            "moving": moving_t1,
            "type_of_transform": ants_type,
            "random_seed": int(random_seed),
            "verbose": False,
        }
        if reg_mask is not None:
            reg_kwargs["moving_mask"] = reg_mask

        reg = ants.registration(**reg_kwargs)
        warped_t1 = reg["warpedmovout"]

        # Persist forward and inverse transforms deterministically
        for src in reg["fwdtransforms"]:
            if src.endswith(".mat"):
                affine_saved = case_cache / "fwd_affine.mat"
                shutil.copy2(src, affine_saved)
            elif src.endswith(".nii.gz") or src.endswith(".nii"):
                fwd_warp_saved = case_cache / "fwd_warp.nii.gz"
                shutil.copy2(src, fwd_warp_saved)

        for src in reg["invtransforms"]:
            if src.endswith(".nii.gz") or src.endswith(".nii"):
                inv_warp_saved = case_cache / "inv_warp.nii.gz"
                shutil.copy2(src, inv_warp_saved)

        # Canonical ANTs transform ordering:
        #   fwd = [fwd_warp, affine] with whichtoinvert = [False, False]
        #   inv = [affine, inv_warp] with whichtoinvert = [True, False]
        if fwd_warp_saved is not None:
            fwd_paths.append(str(fwd_warp_saved))
        if affine_saved is not None:
            fwd_paths.append(str(affine_saved))
            inv_paths.append(str(affine_saved))
            inv_whichtoinvert.append(True)
        if inv_warp_saved is not None:
            inv_paths.append(str(inv_warp_saved))
            inv_whichtoinvert.append(False)

        warped_seg = (
            warp_volume_v2(
                moving_seg,
                fixed_t1,
                fwd_paths,
                volume_type="discrete_mask",
            )
            if moving_seg is not None
            else None
        )
        inv_ho_cort = warp_volume_v2(
            ho_cort,
            moving_t1,
            inv_paths,
            volume_type="maxprob_atlas",
            whichtoinvert=inv_whichtoinvert,
        )
        inv_ho_sub = warp_volume_v2(
            ho_sub,
            moving_t1,
            inv_paths,
            volume_type="maxprob_atlas",
            whichtoinvert=inv_whichtoinvert,
        )

    elapsed_sec = round(time.perf_counter() - t0, 2)

    warped_t1_out = case_cache / "warped_t1.nii.gz"
    ants.image_write(warped_t1, str(warped_t1_out))

    warped_seg_out: Optional[Path] = None
    if warped_seg is not None:
        warped_seg_out = case_cache / "warped_mask_5class.nii.gz"
        ants.image_write(warped_seg, str(warped_seg_out))

    inv_ho_cort_out = case_cache / "ho_cortical_in_patient_native.nii.gz"
    inv_ho_sub_out = case_cache / "ho_subcortical_in_patient_native.nii.gz"
    ants.image_write(inv_ho_cort, str(inv_ho_cort_out))
    ants.image_write(inv_ho_sub, str(inv_ho_sub_out))

    qc_result = evaluate_registration_qc_v2(
        warped_t1_img=warped_t1,
        template_t1_img=fixed_t1,
        template_brain_mask_img=fixed_mask,
        ho_subcortical_img=ho_sub,
        native_t1_img=moving_t1,
        native_mask_img=moving_seg,
        warped_mask_img=warped_seg,
        fwd_warp_path=fwd_warp_saved,
        require_deformation_field=ants_type in ("SyN", "SyNRA"),
        inverse_ho_subcortical_img=inv_ho_sub,
        thresholds=qc_thresholds,
    )

    artifact_paths = {
        "warped_t1": str(warped_t1_out),
        "warped_mask_5class": str(warped_seg_out) if warped_seg_out else None,
        "fwd_transforms": fwd_paths,
        "inv_transforms": inv_paths,
        "inv_whichtoinvert": inv_whichtoinvert,
        "ho_cortical_in_patient_native": str(inv_ho_cort_out),
        "ho_subcortical_in_patient_native": str(inv_ho_sub_out),
    }

    metadata = {
        "pipeline_version": "registration_v2",
        "case_id": case_id,
        "method": method.lower(),
        "ants_transform_type": ants_type,
        "cost_function_masking_used": bool(use_cost_mask),
        "cost_mask_dilate_voxels": int(dilate_voxels) if use_cost_mask else 0,
        "random_seed": int(random_seed),
        "elapsed_seconds": elapsed_sec,
        "itk_threads": os.environ.get("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "default"),
        "t1_path": str(t1_path),
        "t1_sha256": t1_sha,
        "lesion_mask_path": str(lesion_path) if lesion_path else None,
        "lesion_mask_sha256": lesion_sha,
        "template_and_atlas_provenance": {
            **ATLAS_PROVENANCE_V2,
            "mni6_t1_las_sha256": sha256_file(paths["mni6_t1_las"]),
            "mni6_mask_las_sha256": sha256_file(paths["mni6_mask_las"]),
            "ho_cortical_sha256": sha256_file(paths["ho_cortical"]),
            "ho_subcortical_sha256": sha256_file(paths["ho_subcortical"]),
        },
        "interpolation_policy": INTERPOLATION_POLICY_V2,
        "artifact_paths": artifact_paths,
        "qc": qc_result,
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "case_id": case_id,
        "method": method.lower(),
        "from_cache": False,
        "cache_dir": str(case_cache),
        "paths": artifact_paths,
        "qc": qc_result,
        "metadata": metadata,
    }


def apply_cached_registration_v2(
    registration_result: Dict[str, Any],
    volume_path: Union[str, Path],
    *,
    volume_type: str,
    direction: str = "forward",
    template_dir: Union[str, Path] = DEFAULT_TEMPLATE_DIR,
    reference_native_path: Optional[Union[str, Path]] = None,
) -> ants.ANTsImage:
    """Apply a stored v2 registration (forward to MNI152NLin6Asym or inverse to native space)."""
    moving = ants.image_read(str(volume_path))
    art = registration_result["paths"]
    if direction == "forward":
        tpl_paths = resolve_template_and_atlas_paths_v2(template_dir=template_dir)
        fixed = ants.image_read(str(tpl_paths["mni6_t1_las"]))
        return warp_volume_v2(
            moving,
            fixed,
            art["fwd_transforms"],
            volume_type=volume_type,
        )
    if direction == "inverse":
        if reference_native_path is None:
            reference_native_path = registration_result["metadata"]["t1_path"]
        fixed = ants.image_read(str(reference_native_path))
        return warp_volume_v2(
            moving,
            fixed,
            art["inv_transforms"],
            volume_type=volume_type,
            whichtoinvert=art["inv_whichtoinvert"],
        )
    raise ValueError(f"direction must be 'forward' or 'inverse', got '{direction}'.")


# ---------------------------------------------------------------------------
# Exploratory Multi-Compartment Harvard-Oxford Atlas Context (QC-Gated)
# ---------------------------------------------------------------------------

def _cortical_lobe_name(cort_label_id: int) -> str:
    for lobe, ids in HO_LOBE_GROUPS.items():
        if cort_label_id in ids:
            return lobe
    return "Other Cortical"


def _summarize_mask_against_ho(
    binary_mask: np.ndarray,
    cort_arr: np.ndarray,
    sub_arr: np.ndarray,
    ants_ref_img: ants.ANTsImage,
    voxel_volume_mm3: float,
    top_n: int = 8,
) -> Dict[str, Any]:
    """Summarize one binary compartment mask against Harvard-Oxford cortical & subcortical maps."""
    n_vox = int(np.sum(binary_mask))
    vol_ml = round(n_vox * float(voxel_volume_mm3) / 1000.0, 4)
    if n_vox == 0:
        return {
            "present": False,
            "native_voxels": 0,
            "native_volume_ml": 0.0,
            "hemisphere": {"left_pct": 0.0, "right_pct": 0.0, "midline_pct": 0.0, "lateralization": "absent"},
            "top_cortical_regions": [],
            "top_subcortical_regions": [],
            "cortical_lobes": {},
            "unlabeled_atlas_pct": 0.0,
        }

    ijk = np.argwhere(binary_mask)
    ras_mm = lps_to_ras_mm(ants_voxels_to_lps_mm(ants_ref_img, ijk))
    hemi = classify_hemisphere_ras(ras_mm)
    if hemi["left_pct"] >= 80.0:
        lat = "left"
    elif hemi["right_pct"] >= 80.0:
        lat = "right"
    else:
        lat = "bilateral_or_midline"

    c_vals = cort_arr[binary_mask]
    s_vals = sub_arr[binary_mask]

    # Cortical breakdown
    c_u, c_cnt = np.unique(c_vals[c_vals > 0], return_counts=True)
    c_pairs = sorted(zip(c_u.tolist(), c_cnt.tolist()), key=lambda x: -x[1])
    top_cort = [
        {
            "label_id": int(lid),
            "region_name": HO_CORTICAL_LABELS.get(int(lid), f"Cortical {lid}"),
            "lobe": _cortical_lobe_name(int(lid)),
            "voxels": int(cnt),
            "pct_of_compartment": round(100.0 * cnt / n_vox, 2),
        }
        for lid, cnt in c_pairs[:top_n]
    ]

    lobe_totals: Dict[str, int] = {}
    for lid, cnt in c_pairs:
        lb = _cortical_lobe_name(int(lid))
        lobe_totals[lb] = lobe_totals.get(lb, 0) + int(cnt)
    lobes_out = {
        lb: {"voxels": cnt, "pct_of_compartment": round(100.0 * cnt / n_vox, 2)}
        for lb, cnt in sorted(lobe_totals.items(), key=lambda x: -x[1])
    }

    # Subcortical breakdown (includes explicit Left/Right hemisphere prefix in Harvard-Oxford)
    s_u, s_cnt = np.unique(s_vals[s_vals > 0], return_counts=True)
    s_pairs = sorted(zip(s_u.tolist(), s_cnt.tolist()), key=lambda x: -x[1])
    top_sub = [
        {
            "label_id": int(lid),
            "region_name": HO_SUBCORTICAL_LABELS.get(int(lid), f"Subcortical {lid}"),
            "voxels": int(cnt),
            "pct_of_compartment": round(100.0 * cnt / n_vox, 2),
        }
        for lid, cnt in s_pairs[:top_n]
    ]

    # Voxels outside both thr25 cortical and subcortical masks (CSF / cavity / below 25% prob)
    unlabeled_pct = round(100.0 * float(np.sum((c_vals == 0) & (s_vals == 0))) / n_vox, 2)

    return {
        "present": True,
        "native_voxels": n_vox,
        "native_volume_ml": vol_ml,
        "hemisphere": {
            "left_pct": hemi["left_pct"],
            "right_pct": hemi["right_pct"],
            "midline_pct": hemi["midline_pct"],
            "lateralization": lat,
        },
        "top_cortical_regions": top_cort,
        "top_subcortical_regions": top_sub,
        "cortical_lobes": lobes_out,
        "unlabeled_atlas_pct": unlabeled_pct,
    }


def compute_exploratory_atlas_context_v2(
    *,
    native_mask_path: Union[str, Path],
    registration_result: Dict[str, Any],
    top_n_regions: int = 6,
) -> Dict[str, Any]:
    """
    Compute QC-gated exploratory anatomical context for ALL 4 BraTS 2024 compartments
    (NETC, SNFH, ET, RC) plus derived TC (NETC+ET, excluding RC) and WT (NETC+SNFH+ET,
    excluding RC).

    Uses inverse-warped Harvard-Oxford labels projected onto native patient space via
    nearest-neighbor interpolation so that authoritative native compartment volumes (mL)
    are preserved 100% unchanged without Jacobian volume distortion.

    SUPPRESSION RULE: Whenever `registration_result["qc"]["qc_passed"]` is False, atlas
    interpretations are strictly suppressed and no region labels are returned.
    """
    qc = registration_result.get("qc", {})
    qc_passed = bool(qc.get("qc_passed", False))

    native_img = ants.image_read(str(native_mask_path))
    native_arr = np.rint(native_img.numpy()).astype(np.int16)
    native_vox_vol = float(np.prod(native_img.spacing))
    native_volumes = _compute_compartment_volumes_ml(native_arr, native_vox_vol)

    base_payload: Dict[str, Any] = {
        "case_id": registration_result.get("case_id"),
        "method": registration_result.get("method"),
        "interpretation_scope": "exploratory_anatomical_context_only",
        "atlas_edition": ATLAS_PROVENANCE_V2["atlas_edition"],
        "template_edition": ATLAS_PROVENANCE_V2["template_edition"],
        "probability_threshold_pct": ATLAS_PROVENANCE_V2["atlas_probability_threshold_pct"],
        "atlas_license": ATLAS_PROVENANCE_V2["atlas_license"],
        "disclaimer": ATLAS_PROVENANCE_V2["exploratory_disclaimer"],
        "authoritative_native_volumes_ml": native_volumes,
        "rc_excluded_from_tc_and_wt": True,
        "qc_status": qc.get("status", "failed"),
        "qc_passed": qc_passed,
    }

    if not qc_passed:
        return {
            **base_payload,
            "atlas_available": False,
            "status": "suppressed_qc_failed",
            "suppression_reasons": list(qc.get("failure_reasons", ["Registration QC failed"])),
            "compartments": {},
            "derived_regions": {},
        }

    art = registration_result["paths"]
    inv_cort_img = ants.image_read(str(art["ho_cortical_in_patient_native"]))
    inv_sub_img = ants.image_read(str(art["ho_subcortical_in_patient_native"]))
    cort_arr = np.rint(inv_cort_img.numpy()).astype(np.int32)
    sub_arr = np.rint(inv_sub_img.numpy()).astype(np.int32)

    if cort_arr.shape != native_arr.shape or sub_arr.shape != native_arr.shape:
        raise ValueError(
            f"Native mask shape {native_arr.shape} does not match inverse-warped atlas "
            f"shapes {cort_arr.shape} / {sub_arr.shape}."
        )

    compartments = {
        "NETC": _summarize_mask_against_ho(
            native_arr == 1, cort_arr, sub_arr, native_img, native_vox_vol, top_n=top_n_regions
        ),
        "SNFH": _summarize_mask_against_ho(
            native_arr == 2, cort_arr, sub_arr, native_img, native_vox_vol, top_n=top_n_regions
        ),
        "ET": _summarize_mask_against_ho(
            native_arr == 3, cort_arr, sub_arr, native_img, native_vox_vol, top_n=top_n_regions
        ),
        "RC": _summarize_mask_against_ho(
            native_arr == 4, cort_arr, sub_arr, native_img, native_vox_vol, top_n=top_n_regions
        ),
    }
    derived_regions = {
        "TC": _summarize_mask_against_ho(
            (native_arr == 1) | (native_arr == 3),
            cort_arr,
            sub_arr,
            native_img,
            native_vox_vol,
            top_n=top_n_regions,
        ),
        "WT": _summarize_mask_against_ho(
            (native_arr == 1) | (native_arr == 2) | (native_arr == 3),
            cort_arr,
            sub_arr,
            native_img,
            native_vox_vol,
            top_n=top_n_regions,
        ),
        "ALL_FOREGROUND": _summarize_mask_against_ho(
            native_arr > 0,
            cort_arr,
            sub_arr,
            native_img,
            native_vox_vol,
            top_n=top_n_regions,
        ),
    }

    return {
        **base_payload,
        "atlas_available": True,
        "status": "available_exploratory",
        "space_mode": "native_patient_via_inverse_atlas_nn",
        "suppression_reasons": [],
        "compartments": compartments,
        "derived_regions": derived_regions,
    }
