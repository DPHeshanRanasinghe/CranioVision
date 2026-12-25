"""Inference adapters for the three frozen Fold 0 development checkpoints."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np

from src.cranovision.data.labels_v2 import FOREGROUND_LABELS_V2, LABEL_DEFINITIONS_V2, validate_raw_labels
from src.cranovision.data.preprocessing_v2 import MODALITY_ORDER_V2, load_verified_manifest_v2

MODELS = {
    "attention_unet": ("Attention U-Net", "M3E · epoch 17", "CRANIOVISION_ATTENTION_CHECKPOINT", {
        "best.pt": "469023f6bdd36877f8ecde3dbff91280a5c7c05e61da3efb9a5696f5f458d600",
    }),
    "nnunet": ("nnU-Net v2", "Original 50-epoch pilot", "CRANIOVISION_NNUNET_FOLDER", {
        "fold_0/checkpoint_best.pth": "db920fce0a5570266c49a2a0d3a58f59c84447c421347bffd95477ff476d3b80",
        "dataset.json": "21d2fd8aae899b43342c7f9b3573b35ec368564f1ddbc897805904c635186c98",
        "plans.json": "0f82bdaf2fe7128c042cdcdf0dd07a8347e2014193583e6d02ea22b974a6c7f4",
    }),
    "swin_unetr": ("SwinUNETR", "Scratch baseline · epoch 28", "CRANIOVISION_SWIN_CHECKPOINT", {
        "best.pt": "f9f694f131babd529e9e8d2feec1c73ace9a7b31797fb4fa2440de16fac72692",
    }),
}

# Models that passed all predeclared C1-C8 Grad-CAM feasibility criteria (SwinUNETR failed C8 CPU runtime and is withheld).
GRADCAM_MODELS = {
    "attention_unet": {
        "target_layer": "model.1.merge",
        "approx_cpu_seconds": 55,
    },
    "nnunet": {
        "target_layer": "decoder.stages.4",
        "approx_cpu_seconds": 70,
    },
}


def model_files(model_id: str) -> dict[Path, str]:
    _, _, setting, hashes = MODELS[model_id]
    path = os.environ.get(setting)
    if not path:
        return {}
    root = Path(path)
    if model_id == "nnunet":
        return {root / name: digest for name, digest in hashes.items()}
    return {root: hashes["best.pt"]}


def validate_inputs(paths: dict[str, Path]):
    reference = nib.load(paths["t1n"])
    for modality in MODALITY_ORDER_V2:
        image = reference if modality == "t1n" else nib.load(paths[modality])
        if len(image.shape) != 3 or max(image.shape) > 512 or np.prod(image.shape) > 20_000_000:
            raise ValueError("Each input must be a 3D NIfTI within the prototype size limit.")
        if image.shape != reference.shape or not np.allclose(image.affine, reference.affine, atol=1e-5, rtol=0):
            raise ValueError("All four modalities must use the same voxel grid and affine.")
        if not np.isfinite(image.affine).all() or not np.isfinite(image.get_fdata(dtype=np.float32)).all():
            raise ValueError("Inputs must contain finite intensities and valid geometry.")
    spacing = nib.affines.voxel_sizes(reference.affine)
    if np.any(spacing < 0.1) or np.any(spacing > 10) or np.prod(np.ceil(np.array(reference.shape) * spacing)) > 30_000_000:
        raise ValueError("The MRI spacing or physical extent exceeds the prototype limits.")
    if abs(np.linalg.det(reference.affine[:3, :3])) < 1e-6:
        raise ValueError("The input affine must define a valid voxel volume.")
    if reference.header.get_xyzt_units()[0] not in ("mm", "unknown"):
        raise ValueError("MRI spatial units must use millimetres.")
    return reference


def predict(model_id: str, paths: dict[str, Path], case_id: str, output: Path) -> dict:
    import torch

    files = model_files(model_id)
    if not files:
        raise ValueError("Configure the frozen checkpoint before running this model.")
    for path, digest in files.items():
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("A model artifact failed its SHA-256 check.")

    reference = validate_inputs(paths)
    device = torch.device(os.getenv("CRANIOVISION_DEVICE", "cpu"))
    torch.set_num_threads(int(os.getenv("CRANIOVISION_TORCH_THREADS", "4")))
    if model_id == "nnunet":
        from importlib.metadata import version

        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
        from src.cranovision.training.nnunet_v2_fold0_pilot import install_nnunet_save_every_epoch_trainer_v2

        if version("nnunetv2") != "2.6.4":
            raise ValueError("The frozen nnU-Net pilot requires nnunetv2 2.6.4.")
        install_nnunet_save_every_epoch_trainer_v2()
        predictor = nnUNetPredictor(device=device, perform_everything_on_device=False)
        predictor.initialize_from_trained_model_folder(
            os.environ[MODELS[model_id][2]], use_folds=(0,), checkpoint_name="checkpoint_best.pth",
        )
        reader = predictor.plans_manager.image_reader_writer_class()
        volume, properties = reader.read_images([str(paths[m]) for m in MODALITY_ORDER_V2])
        with TemporaryDirectory(dir=output.parent) as directory:
            stem = Path(directory) / "prediction"
            predictor.predict_single_npy_array(volume, properties, output_file_truncated=str(stem))
            native = nib.load(str(stem) + predictor.dataset_json["file_ending"])
            nib.save(native, output)
    else:
        from src.cranovision.inference.sliding_window_v2 import SlidingWindowConfigV2, predict_case_to_native_v2
        from src.cranovision.training.checkpoints_v2 import load_checkpoint_v2

        if model_id == "attention_unet":
            from src.cranovision.training.smoke_test_v2 import ATTENTION_UNET_PRESETS_V2, build_attention_unet_v2

            model = build_attention_unet_v2(ATTENTION_UNET_PRESETS_V2["baseline_full_instancenorm"])
        else:
            from src.cranovision.training.swin_unetr_fold0_v2 import SWIN_UNETR_PRESETS_V2, build_swin_unetr_v2

            model, _ = build_swin_unetr_v2(SWIN_UNETR_PRESETS_V2["swin_unetr_f48"], strict_monai_pin=True)
        load_checkpoint_v2(
            next(iter(files)), model=model, restore_rng=False, map_location="cpu",
            expected_manifest_sha256=load_verified_manifest_v2()["manifest_structure_sha256"],
        )
        predict_case_to_native_v2(
            model.to(device), paths, case_id=case_id, device=device,
            sw_config=SlidingWindowConfigV2(use_amp=device.type == "cuda"),
            save_native_nifti_path=output,
        )

    saved = nib.load(output)
    mask = np.asarray(saved.dataobj)
    if saved.shape != reference.shape or not np.allclose(saved.affine, reference.affine, atol=1e-5, rtol=0):
        raise RuntimeError("Prediction geometry does not match the input MRI.")
    validate_raw_labels(mask, context=f"{case_id}:prototype_prediction")
    voxel_ml = abs(np.linalg.det(reference.affine[:3, :3])) / 1000
    classes = []
    for value in FOREGROUND_LABELS_V2:
        label = LABEL_DEFINITIONS_V2[value]
        classes.append({
            "value": value, "code": label.code, "name": label.name, "color": label.hex_color,
            "volume_ml": float(np.count_nonzero(mask == value) * voxel_ml),
        })
    return {
        "shape": list(saved.shape),
        "spacing_mm": nib.affines.voxel_sizes(saved.affine).tolist(),
        "orientation": list(nib.aff2axcodes(saved.affine)),
        "device": str(device),
        "checkpoint_sha256": next(iter(files.values())),
        "classes": classes,
    }


def compute_attention_unet_gradcam(
    paths: dict[str, Path],
    prediction_path: Path,
    case_id: str,
    target_class: int,
    output: Path,
) -> dict:
    """
    Compute opt-in, class-specific 5-label Grad-CAM for the frozen Attention U-Net
    M3E checkpoint only (reusing the completed job's saved native prediction mask).
    """
    import copy
    import time
    import torch

    from src.cranovision.data.preprocessing_v2 import (
        DEFAULT_PREPROCESS_CONFIG_V2,
        load_case_v2,
        preprocess_loaded_case,
    )
    from src.cranovision.inference.gradcam_v2 import (
        DEFAULT_TARGET_LAYER_V2,
        GradCAMConfigV2,
        compute_gradcam_for_preprocessed_volume_v2,
        load_frozen_m3e_model_v2,
        restore_float_volume_to_native_v2,
        validate_target_class_v2,
    )

    cls_int = validate_target_class_v2(target_class)
    files = model_files("attention_unet")
    if not files:
        raise ValueError("Configure the frozen Attention U-Net M3E checkpoint before running Grad-CAM.")
    ckpt_path, expected_sha = next(iter(files.items()))
    with ckpt_path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha:
            raise ValueError("The Attention U-Net M3E checkpoint failed its SHA-256 check.")

    reference = validate_inputs(paths)
    pred_nii = nib.load(prediction_path)
    pred_mask = np.asarray(pred_nii.dataobj)
    if pred_nii.shape != reference.shape or not np.allclose(pred_nii.affine, reference.affine, atol=1e-5, rtol=0):
        raise ValueError("Saved prediction geometry does not match the input MRI.")
    validate_raw_labels(pred_mask, context=f"{case_id}:gradcam_saved_prediction")

    notice = (
        f"Experimental Attention U-Net M3E-only Grad-CAM ({DEFAULT_TARGET_LAYER_V2}). "
        "Sanity and sensitivity checked on Fold 0 inner validation; clinical validity and generalization remain open."
    )
    label_def = LABEL_DEFINITIONS_V2[cls_int]

    # Fast-path strict absent-target policy: never fabricate attribution when predicted support is empty
    t0 = time.perf_counter()
    n_native_voxels = int(np.count_nonzero(pred_mask == cls_int))
    if n_native_voxels == 0:
        zero_vol = np.zeros(reference.shape, dtype=np.float32)
        hdr = copy.deepcopy(reference.header)
        out_nii = nib.Nifti1Image(zero_vol, reference.affine, header=hdr)
        out_nii.set_data_dtype(np.float32)
        out_nii.header.set_slope_inter(1.0, 0.0)
        output.parent.mkdir(parents=True, exist_ok=True)
        nib.save(out_nii, str(output))
        return {
            "model": "attention_unet",
            "checkpoint_sha256": expected_sha,
            "target_layer": DEFAULT_TARGET_LAYER_V2,
            "target_class": cls_int,
            "target_class_code": label_def.code,
            "target_class_name": label_def.name,
            "status": "target_absent",
            "status_reason": (
                f"Attention U-Net M3E predicted 0 voxels for {label_def.name} ({label_def.code}) on this scan; "
                "heatmap overlay is suppressed instead of fabricating attribution."
            ),
            "n_support_voxels": 0,
            "n_active_windows": 0,
            "raw_max": 0.0,
            "runtime_seconds": round(time.perf_counter() - t0, 3),
            "device": str(os.getenv("CRANIOVISION_DEVICE", "cpu")),
            "experimental_notice": notice,
        }

    # Single-pass load & image-derived v2 preprocessing (aligning the saved native M3E
    # prediction to the exact preprocessed grid without ever loading any reference mask).
    align_paths = {**paths, "seg": prediction_path}
    loaded_pred = load_case_v2(
        align_paths,
        case_id=case_id,
        include_label=True,
        modality_order=DEFAULT_PREPROCESS_CONFIG_V2.modality_order,
    )
    brain_mask_native = (
        (loaded_pred.images[0] != 0)
        | (loaded_pred.images[1] != 0)
        | (loaded_pred.images[2] != 0)
        | (loaded_pred.images[3] != 0)
    )
    ref_header = copy.deepcopy(loaded_pred.reference_header)
    aligned_pp = preprocess_loaded_case(
        loaded_pred, include_label=True, config=DEFAULT_PREPROCESS_CONFIG_V2,
    )
    del loaded_pred

    device = torch.device(os.getenv("CRANIOVISION_DEVICE", "cpu"))
    torch.set_num_threads(int(os.getenv("CRANIOVISION_TORCH_THREADS", "4")))
    model, provenance = load_frozen_m3e_model_v2(
        ckpt_path,
        expected_checkpoint_sha256=expected_sha,
        device=device,
    )
    gc_res = compute_gradcam_for_preprocessed_volume_v2(
        model,
        aligned_pp.image,
        aligned_pp.foreground_mask,
        target_class=cls_int,
        config=GradCAMConfigV2(target_layer_name=DEFAULT_TARGET_LAYER_V2),
        pred_labels_pp=aligned_pp.label,
        device=device,
    )
    restore_float_volume_to_native_v2(
        gc_res["heatmap_pp"],
        aligned_pp.record,
        reference_header=ref_header,
        clip_range=(0.0, 1.0),
        brain_mask_native=brain_mask_native,
        save_nifti_path=output,
    )
    return {
        "model": "attention_unet",
        "checkpoint_sha256": provenance["checkpoint_sha256"],
        "target_layer": gc_res["target_layer_name"],
        "target_class": gc_res["target_class"],
        "target_class_code": gc_res["target_class_code"],
        "target_class_name": gc_res["target_class_name"],
        "status": gc_res["status"],
        "status_reason": gc_res["status_reason"],
        "n_support_voxels": int(gc_res["n_support_voxels"]),
        "n_active_windows": int(gc_res["n_active_windows"]),
        "raw_max": float(gc_res["raw_max"]),
        "runtime_seconds": float(gc_res["total_runtime_seconds"]),
        "device": gc_res["device"],
        "experimental_notice": notice,
    }


def compute_nnunet_gradcam(
    paths: dict[str, Path],
    prediction_path: Path,
    case_id: str,
    target_class: int,
    output: Path,
) -> dict:
    """
    Compute opt-in, class-specific 5-label Grad-CAM for the frozen nnU-Net v2
    50-epoch Fold 0 pilot only (preserving nnU-Net plans/preprocessing and
    reusing the completed job's saved native prediction mask as target support).
    """
    import copy
    import time
    import torch

    from src.cranovision.inference.gradcam_nnunet_v2 import (
        DEFAULT_NNUNET_TARGET_LAYER_V2,
        NNUNetGradCAMConfigV2,
        compute_gradcam_for_preprocessed_volume_nnunet_v2,
        load_frozen_nnunet_model_v2,
        preprocess_case_and_align_prediction_nnunet_v2,
        restore_float_volume_to_native_nnunet_v2,
    )
    from src.cranovision.inference.gradcam_v2 import validate_target_class_v2

    cls_int = validate_target_class_v2(target_class)
    files = model_files("nnunet")
    if not files:
        raise ValueError("Configure the frozen nnU-Net v2 model folder before running Grad-CAM.")
    for path, digest in files.items():
        if not path.is_file():
            raise ValueError(f"Missing required nnU-Net v2 artifact: {path.name}.")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("An nnU-Net v2 model artifact failed its SHA-256 check.")

    reference = validate_inputs(paths)
    pred_nii = nib.load(prediction_path)
    pred_mask = np.asarray(pred_nii.dataobj)
    if pred_nii.shape != reference.shape or not np.allclose(pred_nii.affine, reference.affine, atol=1e-5, rtol=0):
        raise ValueError("Saved prediction geometry does not match the input MRI.")
    validate_raw_labels(pred_mask, context=f"{case_id}:gradcam_nnunet_saved_prediction")

    expected_ckpt_sha = MODELS["nnunet"][3]["fold_0/checkpoint_best.pth"]
    notice = (
        f"Experimental nnU-Net v2-only Grad-CAM ({DEFAULT_NNUNET_TARGET_LAYER_V2}, single unflipped canonical view vs. mirror-TTA prediction). "
        "Sanity and sensitivity checked on Fold 0 inner validation; clinical validity and generalization remain open."
    )
    label_def = LABEL_DEFINITIONS_V2[cls_int]

    # Fast-path strict absent-target policy
    t0 = time.perf_counter()
    n_native_voxels = int(np.count_nonzero(pred_mask == cls_int))
    if n_native_voxels == 0:
        zero_vol = np.zeros(reference.shape, dtype=np.float32)
        hdr = copy.deepcopy(reference.header)
        out_nii = nib.Nifti1Image(zero_vol, reference.affine, header=hdr)
        out_nii.set_data_dtype(np.float32)
        out_nii.header.set_slope_inter(1.0, 0.0)
        output.parent.mkdir(parents=True, exist_ok=True)
        nib.save(out_nii, str(output))
        return {
            "model": "nnunet",
            "checkpoint_sha256": expected_ckpt_sha,
            "target_layer": DEFAULT_NNUNET_TARGET_LAYER_V2,
            "target_class": cls_int,
            "target_class_code": label_def.code,
            "target_class_name": label_def.name,
            "status": "target_absent",
            "status_reason": (
                f"nnU-Net v2 predicted 0 voxels for {label_def.name} ({label_def.code}) on this scan; "
                "heatmap overlay is suppressed instead of fabricating attribution."
            ),
            "n_support_voxels": 0,
            "n_active_windows": 0,
            "raw_max": 0.0,
            "runtime_seconds": round(time.perf_counter() - t0, 3),
            "device": str(os.getenv("CRANIOVISION_DEVICE", "cpu")),
            "experimental_notice": notice,
        }

    device = torch.device(os.getenv("CRANIOVISION_DEVICE", "cpu"))
    torch.set_num_threads(int(os.getenv("CRANIOVISION_TORCH_THREADS", "4")))
    model_folder = Path(os.environ[MODELS["nnunet"][2]])
    predictor, provenance = load_frozen_nnunet_model_v2(
        model_folder,
        fold=0,
        checkpoint_name="checkpoint_best.pth",
        verify_sha256=False,
        device=device,
    )
    if not provenance.get("nnunetv2_version_verified", False):
        raise ValueError("The frozen nnU-Net pilot requires nnunetv2 2.6.4.")
    prep = preprocess_case_and_align_prediction_nnunet_v2(
        predictor,
        paths,
        prediction_path,
        case_id=case_id,
    )
    gc_res = compute_gradcam_for_preprocessed_volume_nnunet_v2(
        predictor.network,
        prep["image_pp"],
        prep["foreground_mask_pp"],
        target_class=cls_int,
        config=NNUNetGradCAMConfigV2(
            target_layer_name=DEFAULT_NNUNET_TARGET_LAYER_V2,
            patch_size=tuple(int(x) for x in predictor.configuration_manager.patch_size),
        ),
        pred_labels_pp=prep["pred_labels_pp"],
        device=device,
    )
    restore_float_volume_to_native_nnunet_v2(
        gc_res["heatmap_pp"],
        prep["properties_pp"],
        transpose_backward=prep["transpose_backward"],
        native_shape=prep["native_shape"],
        native_affine=prep["native_affine"],
        reference_header=prep["reference_header"],
        clip_range=(0.0, 1.0),
        brain_mask_native=prep["brain_mask_native"],
        save_nifti_path=output,
    )
    return {
        "model": "nnunet",
        "checkpoint_sha256": provenance["artifact_sha256"].get("fold_0/checkpoint_best.pth", expected_ckpt_sha),
        "target_layer": gc_res["target_layer_name"],
        "target_class": gc_res["target_class"],
        "target_class_code": gc_res["target_class_code"],
        "target_class_name": gc_res["target_class_name"],
        "status": gc_res["status"],
        "status_reason": gc_res["status_reason"],
        "n_support_voxels": int(gc_res["n_support_voxels"]),
        "n_active_windows": int(gc_res["n_active_windows"]),
        "raw_max": float(gc_res["raw_max"]),
        "runtime_seconds": float(gc_res["total_runtime_seconds"]),
        "device": gc_res["device"],
        "experimental_notice": notice,
    }


def compute_model_gradcam(
    model_id: str,
    paths: dict[str, Path],
    prediction_path: Path,
    case_id: str,
    target_class: int,
    output: Path,
) -> dict:
    """Dispatch opt-in class-specific Grad-CAM strictly for models passing C1-C8."""
    if model_id == "attention_unet":
        return compute_attention_unet_gradcam(paths, prediction_path, case_id, target_class, output)
    if model_id == "nnunet":
        return compute_nnunet_gradcam(paths, prediction_path, case_id, target_class, output)
    raise ValueError(
        f"Experimental Grad-CAM is not enabled for {model_id!r}. "
        "It is validated for Attention U-Net M3E and nnU-Net v2 only, and withheld for SwinUNETR (failed C8 CPU runtime gate)."
    )
