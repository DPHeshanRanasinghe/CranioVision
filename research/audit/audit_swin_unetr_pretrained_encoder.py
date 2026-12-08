"""CPU-only audit of the official legacy MONAI Swin encoder against our baseline.

Does not save a model, call its forward method, train, or read MRI data.
The temporary model transfer is a compatibility proof, not a production loader.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
EXPECTED_SHA256 = "1cf19eca3ed0472daf33dedd2f095b118db16edac0fc53d9e878f328ca68c988"
EXCLUDED_SOURCE_KEYS = {
    "module.norm.weight", "module.norm.bias",
    "module.convTrans3d.weight", "module.convTrans3d.bias",
    "module.rotation_head.weight", "module.rotation_head.bias",
    "module.contrastive_head.weight", "module.contrastive_head.bias",
}
PATCH_KEY = "swinViT.patch_embed.proj.weight"


def _fingerprint(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def audit(checkpoint_path: Path) -> dict:
    with checkpoint_path.open("rb") as stream:
        actual_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual_sha != EXPECTED_SHA256:
        raise ValueError(f"Official candidate checkpoint differs from audited bytes: {actual_sha}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    source = checkpoint["state_dict"]
    if len(source) != 134 or not all(
        torch.isfinite(value).all().item() for value in source.values() if value.is_floating_point()
    ):
        raise ValueError("Unexpected state schema or nonfinite source tensor")

    from src.cranovision.training.swin_unetr_fold0_v2 import (
        SWIN_UNETR_PRESETS_V2, build_swin_unetr_v2,
    )
    model, _ = build_swin_unetr_v2(
        SWIN_UNETR_PRESETS_V2["swin_unetr_f48"], seed=20260501, strict_monai_pin=True
    )
    target = model.state_dict()
    initial_random = {k:v for k,v in target.items() if not k.startswith("swinViT.")}
    random_fingerprint = _fingerprint(initial_random)
    mapping, exact_shapes, mismatches, excluded = {}, [], [], []
    for key, value in source.items():
        if key in EXCLUDED_SOURCE_KEYS:
            excluded.append(key)
            continue
        mapped = "swinViT." + key.removeprefix("module.")
        mapped = mapped.replace(".mlp.fc1.", ".mlp.linear1.").replace(".mlp.fc2.", ".mlp.linear2.")
        if mapped not in target or not mapped.startswith("swinViT."):
            raise ValueError(f"Unreviewed source key: {key}")
        if value.shape != target[mapped].shape:
            mismatches.append({"source":key, "target":mapped, "source_shape":list(value.shape), "target_shape":list(target[mapped].shape)})
            if mapped != PATCH_KEY or tuple(value.shape) != (48,1,2,2,2) or tuple(target[mapped].shape) != (48,4,2,2,2):
                raise ValueError(f"Unreviewed shape mismatch: {key}")
            value = value.repeat(1,4,1,1,1) / 4.0
        else:
            exact_shapes.append(mapped)
        mapping[mapped] = value
    if set(excluded) != EXCLUDED_SOURCE_KEYS or len(mismatches) != 1:
        raise ValueError("Source exclusions or patch mismatch changed")
    if set(mapping) != {k for k in target if k.startswith("swinViT.")}:
        raise ValueError("Encoder coverage is incomplete")
    target.update(mapping)
    model.load_state_dict(target, strict=True)
    loaded = model.state_dict()
    assert all(torch.equal(loaded[k],v) for k,v in mapping.items())
    assert _fingerprint({k:v for k,v in loaded.items() if not k.startswith("swinViT.")}) == random_fingerprint

    patch = source["module.patch_embed.proj.weight"]
    # Tensor.copy_ silently broadcasts this shape; callers must not rely on shape rejection.
    broadcast_probe = torch.empty_like(loaded[PATCH_KEY])
    broadcast_probe.copy_(patch)
    assert torch.equal(broadcast_probe, patch.repeat(1,4,1,1,1))
    x = torch.randn(1,1,4,4,4)
    bias = source["module.patch_embed.proj.bias"]
    original = F.conv3d(x, patch, bias, stride=2)
    adapted = F.conv3d(x.repeat(1,4,1,1,1), loaded[PATCH_KEY], bias, stride=2)
    assert torch.allclose(original, adapted, atol=1e-5, rtol=1e-5)
    params = dict(model.named_parameters())
    transferred = sum(params[k].numel() for k in mapping if k in params)
    total = sum(p.numel() for p in model.parameters())
    assert total == 62192039 and transferred == 8063154
    return {
        "checkpoint_sha256":actual_sha, "checkpoint_bytes":checkpoint_path.stat().st_size,
        "restricted_weights_only_load_succeeded":True, "source_state_tensors":len(source),
        "exact_shape_matches":len(exact_shapes), "shape_mismatches":mismatches,
        "excluded_source_tensors":sorted(excluded), "encoder_state_tensors_loaded":len(mapping),
        "total_parameters":total, "transferred_encoder_parameters":transferred,
        "transferred_fraction":transferred/total, "random_parameters_remaining":total-transferred,
        "random_non_encoder_state_tensors_unchanged":len(initial_random),
        "all_loaded_tensors_exactly_verified":True, "strict_complete_target_state_load_passed":True,
        "non_encoder_fingerprint_before_and_after":random_fingerprint,
        "synthetic_identical_channel_projection_max_abs_error":float((original-adapted).abs().max()),
        "legacy_copy_silently_broadcasts_unscaled_input_kernel":True,
        "cpu_only":True, "training_or_mri_inference_executed":False,
        "production_model_or_checkpoint_saved":False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()
    if args.checkpoint.resolve() == args.output_json.resolve():
        raise ValueError("Output must not overwrite the input checkpoint")
    torch.set_num_threads(2)
    result = audit(args.checkpoint)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
