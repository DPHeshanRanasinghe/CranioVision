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
