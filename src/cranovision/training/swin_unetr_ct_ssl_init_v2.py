"""
CranioVision — Controlled CT-Self-Supervised Encoder Initialization Experiment
for Five-Class SwinUNETR Fold 0 (v2).

Experiment label:
  CT-to-MRI encoder transfer with declared 1-to-4-channel patch-kernel adaptation.
  Improvement over the frozen fresh-weight SwinUNETR Fold 0 baseline
  (Macro-4 All-State Dice 0.6581058633, displayed ep 28 / 3,304 updates, ordinary
  single-view inference) is an UNTESTED HYPOTHESIS, NOT an expected result.

Design guarantees (reusing swin_unetr_fold0_v2 runner & recovery mechanisms):
  1. Initializes ONLY the audited transformer encoder (``swinViT.*``: 126 state
     tensors, 8,063,154 / 62,192,039 parameters = 12.965%) from the officially
     audited CT self-supervised checkpoint ``model_swinvit.pt`` (release 0.8.1,
     asset ID 66378902, 411,162,269 bytes, SHA-256 1cf19eca...c988; audit commit
     fcb9436fd0899fba5c08dc4687536334ba689ba1).
  2. Verifies exact file byte count & SHA-256 before loading with restricted
     ``torch.load(..., map_location="cpu", weights_only=True)``. Explicitly
     discards upstream ``epoch`` and ``optimizer`` state; never imports
     checkpoint-supplied code; never calls MONAI's ``SwinUNETR.load_from()``.
  3. Explicitly excludes the 8 audited source-only tensors (``module.norm.*``,
     ``module.convTrans3d.*``, ``module.rotation_head.*``,
     ``module.contrastive_head.*``), remaps legacy ``module.`` / ``.mlp.fc{1,2}.``
     keys to MONAI 1.5.2 ``swinViT.`` / ``.mlp.linear{1,2}.`` keys, adapts ONLY
     ``swinViT.patch_embed.proj.weight`` from ``[48, 1, 2, 2, 2]`` to
     ``[48, 4, 2, 2, 2]`` via ``weight_1ch.repeat(1, 4, 1, 1, 1) / 4.0`` while
     copying ``swinViT.patch_embed.proj.bias`` unchanged, and strictly rejects
     any unexpected key, missing encoder key, unreviewed shape mismatch, or
     non-finite tensor.
  4. Loads the assembled complete target state dict with ``strict=True`` and
     verifies bit-for-bit identity of all 33 non-encoder state tensors (CNN
     branches, bottleneck, decoder, 5-class output head; 54,128,885 parameters =
     87.035%) against the same-seed (20260501) fresh baseline initialization,
     consuming ZERO RNG calls during transfer.
  5. Keeps architecture, seed 20260501, Fold 0 patient-grouped split,
     preprocessing, sampling/augmentation, unweighted SoftmaxDiceCELossV2,
     fresh AdamW/CosineAnnealingLR/GradScaler, 50-epoch ceiling, val every 2
     epochs, early stopping (patience=5, min_delta=0.002), checkpoint selection,
     ordinary single-view sliding-window inference, and strict outer-test lock
     100% identical to the scratch baseline. No TTA, freezing, postprocessing,
     new losses, or learning-rate changes.
  6. Enforces strict output isolation from the scratch baseline and all prior
     runs, verifies epoch-by-epoch sampling-plan parity against the scratch run,
     and keeps both preflight and training disabled by default.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from ..analysis.dataset_audit import compute_file_sha256
from ..data.loaders_v2 import PatientBalancedScanSamplerV2, PatientBalancedSamplerConfigV2
from ..data.patient_splits import DEFAULT_MANIFEST_PATH, parse_case_id
from ..data.preprocessing_v2 import load_verified_manifest_v2
from .pilot_train_v2 import _write_json_atomic, hash_sampling_plan_v2
from .swin_unetr_fold0_v2 import (
    DATASET_PROVENANCE_DISCLOSURE_V2,
    SWIN_UNETR_DEFAULT_SEED,
    SWIN_UNETR_EXPECTED_PARAMS_F48,
    SWIN_UNETR_MONAI_PACKAGE_PIN,
    SWIN_UNETR_PRESETS_V2,
    SwinUNETRArchConfigV2,
    SwinUNETRFold0ConfigV2,
    build_swin_unetr_pipeline_comparison_spec_v2,
    build_swin_unetr_v2,
    evaluate_swin_unetr_best_and_last_v2,
    run_swin_unetr_fold0_baseline_v2,
    run_swin_unetr_t4_preflight_v2,
    stage_swin_unetr_resumed_run_dir_v2,
    verify_swin_unetr_output_isolation_v2,
)

# ══════════════════════════════════════════════════════════════════════════════
# 1. AUDITED OFFICIAL ARTIFACT, TRANSFER & PROVENANCE CONSTANTS
# ══════════════════════════════════════════════════════════════════════════════

CT_SSL_INIT_V2_VERSION = "cranovision_swin_unetr_ct_ssl_init_v2.0.0"
CT_SSL_DEFAULT_RUN_ID = "swin_unetr_fold0_ct_ssl_enc_init_50ep"
CT_SSL_DEFAULT_OUTPUT_SUBDIR = "swin_unetr_fold0_ct_ssl_enc_init"
CT_SSL_DEFAULT_LABEL = (
    "Controlled CT-to-MRI Self-Supervised Encoder Transfer for Five-Class SwinUNETR Fold 0 "
    "(Audited model_swinvit.pt, 1->4 Channel Adaptation repeat/4, 8.06M/62.19M Params Initialized, "
    "Seed 20260501, Ordinary 1-View Inference — Exploratory Hypothesis, NOT Certified Leakage-Free)"
)

# Audited official checkpoint provenance (commit fcb9436fd0899fba5c08dc4687536334ba689ba1)
CT_SSL_AUDIT_COMMIT_SHA = "fcb9436fd0899fba5c08dc4687536334ba689ba1"
CT_SSL_OFFICIAL_PUBLISHER = "Project-MONAI/MONAI-extra-test-data"
CT_SSL_OFFICIAL_RELEASE_TAG = "0.8.1"
CT_SSL_OFFICIAL_ASSET_NAME = "model_swinvit.pt"
CT_SSL_OFFICIAL_ASSET_ID = 66378902
CT_SSL_OFFICIAL_DOWNLOAD_URL = (
    "https://github.com/Project-MONAI/MONAI-extra-test-data/releases/download/0.8.1/model_swinvit.pt"
)
CT_SSL_EXPECTED_BYTES = 411_162_269
CT_SSL_EXPECTED_SHA256 = "1cf19eca3ed0472daf33dedd2f095b118db16edac0fc53d9e878f328ca68c988"
CT_SSL_SOURCE_REPO_COMMIT = "727fe99f78bd0cf23ba950d5bb1274c873c4d8d3"
CT_SSL_ARTIFACT_REPO_COMMIT = "8a83aaed6632a4cfc11d47c84f7e973099ae0f20"

# Exact audited tensor & parameter coverage on swin_unetr_f48 (MONAI 1.5.2)
CT_SSL_EXPECTED_SOURCE_TENSOR_COUNT = 134
CT_SSL_EXPECTED_EXACT_MATCH_COUNT = 125
CT_SSL_EXPECTED_ENCODER_STATE_TENSORS = 126
CT_SSL_EXPECTED_NON_ENCODER_STATE_TENSORS = 33
CT_SSL_EXPECTED_TRANSFERRED_PARAMS = 8_063_154
CT_SSL_EXPECTED_REMAINING_RANDOM_PARAMS = 54_128_885
CT_SSL_EXPECTED_TRANSFERRED_FRACTION = CT_SSL_EXPECTED_TRANSFERRED_PARAMS / float(SWIN_UNETR_EXPECTED_PARAMS_F48)

CT_SSL_EXCLUDED_SOURCE_KEYS: frozenset[str] = frozenset(
    {
        "module.norm.weight",
        "module.norm.bias",
        "module.convTrans3d.weight",
        "module.convTrans3d.bias",
        "module.rotation_head.weight",
        "module.rotation_head.bias",
        "module.contrastive_head.weight",
        "module.contrastive_head.bias",
    }
)
CT_SSL_PATCH_EMBED_WEIGHT_KEY = "swinViT.patch_embed.proj.weight"
CT_SSL_PATCH_EMBED_BIAS_KEY = "swinViT.patch_embed.proj.bias"
CT_SSL_CHANNEL_ADAPTATION_POLICY = "repeat_1ch_to_4ch_divide_by_4_bias_unchanged"
CT_SSL_INIT_MODE = "ct_ssl_swinvit_encoder_transfer_1to4_avg"

# Frozen scratch baseline reference (for protocol & comparison metadata)
SCRATCH_BASELINE_REFERENCE_V2: Dict[str, Any] = {
    "run_id": "swin_unetr_fold0_baseline_50ep",
    "code_commit_sha": "9f86df4063b254976fb8322735f150cb7a31d699",
    "best_epoch_zero_based": 27,
    "best_epoch_one_based": 28,
    "best_optimizer_updates": 3304,
    "completed_epochs": 38,
    "completed_optimizer_updates": 4484,
    "inference_mode": "ordinary_single_view_sliding_window",
    "macro4_all_state_dice": 0.6581058633,
    "macro4_present_ref_dice": 0.7564934224,
    "rc_present_ref_dice": 0.837446,
    "netc_present_ref_dice": 0.309011,
    "et_overlap_disjoint_fn": [26, 4, 2],
    "netc_overlap_disjoint_fn": [13, 0, 4],
    "rc_empty_ref_fp_voxels": 44495,
    "rc_empty_ref_specificity": 0.0,
    "mirror_tta_status": "documented_negative_result_under_primary_metric (0.6450937996)",
}

CT_SSL_PROVENANCE_AND_LICENSE_EVIDENCE_V2: Dict[str, Any] = {
    "experiment_label": "CT-to-MRI encoder transfer with declared 1-to-4-channel adaptation",
    "hypothesis_status": "Improvement is an untested hypothesis, not an expected result.",
    "audit_commit_sha": CT_SSL_AUDIT_COMMIT_SHA,
    "audit_document": "research/audit/SWIN_UNETR_PRETRAINED_ENCODER_AUDIT.md",
    "artifact": {
        "filename": CT_SSL_OFFICIAL_ASSET_NAME,
        "publisher_host": CT_SSL_OFFICIAL_PUBLISHER,
        "release_tag": CT_SSL_OFFICIAL_RELEASE_TAG,
        "download_url": CT_SSL_OFFICIAL_DOWNLOAD_URL,
        "github_release_asset_id": CT_SSL_OFFICIAL_ASSET_ID,
        "bytes": CT_SSL_EXPECTED_BYTES,
        "locally_audited_sha256": CT_SSL_EXPECTED_SHA256,
        "publisher_digest_note": (
            "The GitHub release API supplies no independent checksum or signature for this asset; "
            "the pinned SHA-256 verifies exact equality to the locally audited bytes."
        ),
        "research_contributions_commit": CT_SSL_SOURCE_REPO_COMMIT,
        "artifact_repo_commit": CT_SSL_ARTIFACT_REPO_COMMIT,
        "pretraining_paper": "Tang et al., CVPR 2022 (Self-Supervised Pre-Training of Swin Transformers for 3D Medical Image Analysis)",
    },
    "license_evidence_and_boundary": {
        "research_contributions_repo_license": "Apache-2.0",
        "artifact_host_repo_license": "Apache-2.0",
        "asset_specific_weight_license_or_model_card_supplied": False,
        "boundary_statement": (
            "Repository-level Apache-2.0 licenses were recorded for Project-MONAI/research-contributions "
            "and Project-MONAI/MONAI-extra-test-data. No asset-specific model card, separate weight-license "
            "statement, or release-body notice was supplied. Retain applicable notices and cite Tang et al., "
            "CVPR 2022. No unrestricted redistribution, clinical, or commercial suitability is claimed."
        ),
    },
    "pretraining_cohort_and_overlap_limits": {
        "modality": "CT (CT-to-MRI cross-modality transfer; NOT glioma MRI pretrained)",
        "reported_volume_count": "~5,050 CT volumes (self-supervised rotation, reconstruction, contrastive)",
        "named_collections": ["HNSCC", "LUNA16", "TCIA CT Colonography", "TCIA COVID-19", "LIDC"],
        "retrieved_manifest_entries_total": 5019,
        "retrieved_manifest_train_entries": 4759,
        "retrieved_manifest_val_entries": 260,
        "brats_case_id_string_matches": 0,
        "certified_leakage_free": False,
        "patient_overlap_verified": False,
        "overlap_limit_statement": (
            "No BraTS MRI use is reported in the documented CT pretraining sources and no local BraTS "
            "case-ID strings appear in the 5,019 manifest entries. However, CT file paths and BraTS MRI "
            "base IDs share no common patient-identity mapping, and exact training membership of these "
            "checkpoint bytes was not independently reconstructed or attested. Do NOT describe this "
            "initializer as certified leakage-free or patient-overlap verified."
        ),
    },
    "parameter_coverage_disclosure": {
        "fully_pretrained": False,
        "total_parameters": SWIN_UNETR_EXPECTED_PARAMS_F48,
        "transferred_encoder_parameters": CT_SSL_EXPECTED_TRANSFERRED_PARAMS,
        "transferred_fraction": round(CT_SSL_EXPECTED_TRANSFERRED_FRACTION, 6),
        "remaining_fresh_random_parameters": CT_SSL_EXPECTED_REMAINING_RANDOM_PARAMS,
        "summary": (
            "Only the transformer encoder (swinViT.*: 8,063,154 of 62,192,039 parameters = 12.965%) is "
            "initialized from model_swinvit.pt with declared 1->4 channel adaptation; all CNN branches, "
            "bottleneck, decoder, and 5-class output parameters (54,128,885 = 87.035%) remain freshly "
            "initialized from seed 20260501. Do NOT describe this model as fully pretrained."
        ),
    },
}


# ══════════════════════════════════════════════════════════════════════════════
# 2. CHECKPOINT ACQUISITION & STRICT AUDITED TENSOR TRANSFER
# ══════════════════════════════════════════════════════════════════════════════

def _state_dict_fingerprint(state: Mapping[str, torch.Tensor]) -> str:
    """Deterministic SHA-256 over sorted tensor keys, shapes, dtypes, and bytes."""
    digest = hashlib.sha256()
    for key in sorted(state.keys()):
        t = state[key].detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tuple(t.shape)).encode("utf-8"))
        digest.update(str(t.dtype).encode("utf-8"))
        digest.update(t.numpy().tobytes())
    return digest.hexdigest()


def verify_audited_ct_ssl_checkpoint_file_v2(
    checkpoint_path: Path,
    *,
    expected_sha256: str = CT_SSL_EXPECTED_SHA256,
    expected_bytes: Optional[int] = CT_SSL_EXPECTED_BYTES,
) -> Dict[str, Any]:
    """Verify exact byte length and SHA-256 of the source CT-SSL checkpoint."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audited CT-SSL source checkpoint not found: {path}")
    actual_bytes = int(path.stat().st_size)
    if expected_bytes is not None and actual_bytes != int(expected_bytes):
        raise ValueError(
            f"CT-SSL checkpoint byte-length mismatch at {path}: actual={actual_bytes}, expected={expected_bytes}."
        )
    actual_sha = compute_file_sha256(path)
    if actual_sha.lower() != str(expected_sha256).lower():
        raise ValueError(
            f"CT-SSL checkpoint SHA-256 mismatch at {path}: actual={actual_sha}, expected={expected_sha256}."
        )
    return {
        "checkpoint_path": str(path.resolve()),
        "bytes": actual_bytes,
        "sha256": actual_sha,
        "verified": True,
    }


def ensure_audited_ct_ssl_checkpoint_v2(
    dest_path: Path,
    *,
    search_paths: Sequence[Path] = (),
    download_url: str = CT_SSL_OFFICIAL_DOWNLOAD_URL,
    expected_sha256: str = CT_SSL_EXPECTED_SHA256,
    expected_bytes: int = CT_SSL_EXPECTED_BYTES,
    allow_download: bool = True,
    timeout_seconds: int = 180,
) -> Dict[str, Any]:
    """
    Locate an existing verified ``model_swinvit.pt`` or atomically download it
    from the pinned official GitHub release URL and verify exact bytes + SHA-256.
    """
    dest = Path(dest_path)
    for cand in [dest, *(Path(p) for p in search_paths)]:
        if cand.is_file():
            info = verify_audited_ct_ssl_checkpoint_file_v2(
                cand, expected_sha256=expected_sha256, expected_bytes=expected_bytes
            )
            info["source"] = "local_verified"
            return info

    if not allow_download:
        raise FileNotFoundError(
            f"Audited CT-SSL checkpoint not found at {dest} or search_paths and allow_download=False."
        )

    dest.parent.mkdir(parents=True, exist_ok=True)
    token = f"{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}"
    tmp = dest.parent / f".{dest.name}.{token}.tmp"
    try:
        req = urllib.request.Request(download_url, headers={"User-Agent": "CranioVision-CT-SSL-Init/2.0"})
        with urllib.request.urlopen(req, timeout=int(timeout_seconds)) as resp, tmp.open("wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        verify_audited_ct_ssl_checkpoint_file_v2(
            tmp, expected_sha256=expected_sha256, expected_bytes=expected_bytes
        )
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)

    info = verify_audited_ct_ssl_checkpoint_file_v2(
        dest, expected_sha256=expected_sha256, expected_bytes=expected_bytes
    )
    info["source"] = "downloaded_official_release_verified"
    info["download_url"] = download_url
    return info


def apply_audited_ct_ssl_encoder_init_v2(
    model: nn.Module,
    checkpoint_path: Path,
    *,
    expected_sha256: str = CT_SSL_EXPECTED_SHA256,
    expected_bytes: Optional[int] = CT_SSL_EXPECTED_BYTES,
    strict_official_counts: bool = True,
) -> Dict[str, Any]:
    """
    Apply the explicitly audited CT self-supervised encoder initialization to a
    freshly seeded 5-class MONAI 1.5.2 ``SwinUNETR`` model.

    Strictly guarantees:
      - Exact source checkpoint bytes & SHA-256 verification.
      - Restricted ``torch.load(..., map_location="cpu", weights_only=True)``.
      - Upstream ``epoch`` and ``optimizer`` keys are explicitly ignored.
      - Exact exclusion of the 8 documented source-only tensors.
      - Explicit rejection of ANY unexpected key, unreviewed shape mismatch,
        non-finite tensor, or incomplete ``swinViT.*`` encoder coverage.
      - Declared 1->4 channel patch-kernel adaptation:
        ``weight_4ch = weight_1ch.repeat(1, 4, 1, 1, 1) / 4.0``; bias copied
        unchanged. Never uses MONAI's ``SwinUNETR.load_from()``.
      - Complete target state loaded via ``strict=True``.
      - Exact bit-for-bit verification of every transferred encoder tensor AND
        every non-encoder tensor (CNN branches, bottleneck, decoder, output head).
      - ZERO RNG calls consumed during transfer.
    """
    file_info = verify_audited_ct_ssl_checkpoint_file_v2(
        checkpoint_path,
        expected_sha256=expected_sha256,
        expected_bytes=expected_bytes,
    )
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, Mapping) or "state_dict" not in checkpoint:
        raise ValueError("CT-SSL checkpoint must be a mapping containing 'state_dict'.")
    source = checkpoint["state_dict"]
    if not isinstance(source, Mapping):
        raise ValueError("CT-SSL checkpoint['state_dict'] must be a mapping of tensors.")

    upstream_top_keys = sorted(str(k) for k in checkpoint.keys())
    if strict_official_counts and len(source) != CT_SSL_EXPECTED_SOURCE_TENSOR_COUNT:
        raise ValueError(
            f"Unexpected source state_dict tensor count: actual={len(source)}, "
            f"expected={CT_SSL_EXPECTED_SOURCE_TENSOR_COUNT}."
        )

    for k, v in source.items():
        if not isinstance(v, torch.Tensor):
            raise ValueError(f"Non-tensor entry in source state_dict: {k!r}")
        if v.is_floating_point() and not bool(torch.isfinite(v).all().item()):
            raise ValueError(f"Non-finite floating tensor in source state_dict: {k!r}")

    target = model.state_dict()
    expected_encoder_keys = {k for k in target if k.startswith("swinViT.")}
    non_encoder_before = {k: v.detach().cpu().clone() for k, v in target.items() if not k.startswith("swinViT.")}
    non_encoder_fp_before = _state_dict_fingerprint(non_encoder_before)

    mapped_tensors: Dict[str, torch.Tensor] = {}
    exact_shape_matches: List[str] = []
    adapted_tensors: List[Dict[str, Any]] = []
    excluded_seen: List[str] = []

    for src_key, src_val in source.items():
        if src_key in CT_SSL_EXCLUDED_SOURCE_KEYS:
            excluded_seen.append(src_key)
            continue
        if not src_key.startswith("module."):
            raise ValueError(f"Unexpected non-module source key (refusing transfer): {src_key!r}")

        dst_key = "swinViT." + src_key.removeprefix("module.")
        dst_key = dst_key.replace(".mlp.fc1.", ".mlp.linear1.").replace(".mlp.fc2.", ".mlp.linear2.")
        if dst_key not in target or not dst_key.startswith("swinViT."):
            raise ValueError(f"Unexpected or non-encoder source key: {src_key!r} -> {dst_key!r}")
        if dst_key in mapped_tensors:
            raise ValueError(f"Duplicate target mapping detected for {dst_key!r} from {src_key!r}")

        dst_ref = target[dst_key]
        val_cpu = src_val.detach().cpu()

        if tuple(val_cpu.shape) != tuple(dst_ref.shape):
            is_valid_patch_kernel = (
                dst_key == CT_SSL_PATCH_EMBED_WEIGHT_KEY
                and len(val_cpu.shape) == 5
                and len(dst_ref.shape) == 5
                and int(val_cpu.shape[1]) == 1
                and int(dst_ref.shape[1]) == 4
                and int(val_cpu.shape[0]) == int(dst_ref.shape[0])
                and tuple(val_cpu.shape[2:]) == (2, 2, 2)
                and tuple(dst_ref.shape[2:]) == (2, 2, 2)
            )
            if not is_valid_patch_kernel:
                raise ValueError(
                    f"Unreviewed shape mismatch for {src_key!r} -> {dst_key!r}: "
                    f"source={list(val_cpu.shape)}, target={list(dst_ref.shape)}."
                )
            adapted = (val_cpu.repeat(1, 4, 1, 1, 1) / 4.0).to(dtype=dst_ref.dtype, device=dst_ref.device)
            adapted_tensors.append(
                {
                    "source_key": src_key,
                    "target_key": dst_key,
                    "source_shape": list(val_cpu.shape),
                    "target_shape": list(dst_ref.shape),
                    "adaptation_policy": CT_SSL_CHANNEL_ADAPTATION_POLICY,
                }
            )
            mapped_tensors[dst_key] = adapted
        else:
            exact_shape_matches.append(dst_key)
            mapped_tensors[dst_key] = val_cpu.to(dtype=dst_ref.dtype, device=dst_ref.device)

    # Strict exclusion, mismatch, and coverage verification
    if set(excluded_seen) != CT_SSL_EXCLUDED_SOURCE_KEYS:
        missing_excl = sorted(CT_SSL_EXCLUDED_SOURCE_KEYS - set(excluded_seen))
        raise ValueError(
            f"Excluded source-only tensor set did not match audited contract: missing={missing_excl}."
        )
    if len(adapted_tensors) != 1 or adapted_tensors[0]["target_key"] != CT_SSL_PATCH_EMBED_WEIGHT_KEY:
        raise ValueError(
            f"Expected exactly one audited patch-embedding adaptation, got {adapted_tensors!r}."
        )
    if set(mapped_tensors.keys()) != expected_encoder_keys:
        missing_enc = sorted(expected_encoder_keys - set(mapped_tensors.keys()))
        extra_enc = sorted(set(mapped_tensors.keys()) - expected_encoder_keys)
        raise ValueError(
            f"Incomplete or extra encoder coverage: missing={missing_enc}, extra={extra_enc}."
        )

    if strict_official_counts:
        if len(exact_shape_matches) != CT_SSL_EXPECTED_EXACT_MATCH_COUNT:
            raise ValueError(
                f"Expected {CT_SSL_EXPECTED_EXACT_MATCH_COUNT} exact-shape matches, got {len(exact_shape_matches)}."
            )
        if len(mapped_tensors) != CT_SSL_EXPECTED_ENCODER_STATE_TENSORS:
            raise ValueError(
                f"Expected {CT_SSL_EXPECTED_ENCODER_STATE_TENSORS} encoder state tensors, got {len(mapped_tensors)}."
            )
        if len(non_encoder_before) != CT_SSL_EXPECTED_NON_ENCODER_STATE_TENSORS:
            raise ValueError(
                f"Expected {CT_SSL_EXPECTED_NON_ENCODER_STATE_TENSORS} non-encoder state tensors, "
                f"got {len(non_encoder_before)}."
            )

    # Assemble complete target state and load with strict=True
    assembled_target = dict(target)
    assembled_target.update(mapped_tensors)
    model.load_state_dict(assembled_target, strict=True)

    # Post-load exact verification (encoder exact match + bias unchanged + non-encoder bit-identical)
    loaded = model.state_dict()
    for k, expected_val in mapped_tensors.items():
        if not torch.equal(loaded[k].detach().cpu(), expected_val.detach().cpu()):
            raise RuntimeError(f"Post-load encoder tensor verification failed for {k!r}.")

    src_bias = source["module.patch_embed.proj.bias"].detach().cpu().to(dtype=loaded[CT_SSL_PATCH_EMBED_BIAS_KEY].dtype)
    if not torch.equal(loaded[CT_SSL_PATCH_EMBED_BIAS_KEY].detach().cpu(), src_bias):
        raise RuntimeError("Patch-embedding bias was not copied unchanged.")

    non_encoder_after = {k: v.detach().cpu() for k, v in loaded.items() if not k.startswith("swinViT.")}
    non_encoder_fp_after = _state_dict_fingerprint(non_encoder_after)
    if non_encoder_fp_after != non_encoder_fp_before:
        raise RuntimeError(
            f"Non-encoder parameters mutated during transfer! "
            f"before={non_encoder_fp_before}, after={non_encoder_fp_after}"
        )

    params = dict(model.named_parameters())
    total_params = sum(p.numel() for p in model.parameters())
    transferred_params = sum(params[k].numel() for k in mapped_tensors if k in params)
    remaining_params = total_params - transferred_params

    if strict_official_counts:
        if total_params != SWIN_UNETR_EXPECTED_PARAMS_F48:
            raise ValueError(f"Expected {SWIN_UNETR_EXPECTED_PARAMS_F48} total params, got {total_params}.")
        if transferred_params != CT_SSL_EXPECTED_TRANSFERRED_PARAMS:
            raise ValueError(
                f"Expected {CT_SSL_EXPECTED_TRANSFERRED_PARAMS} transferred params, got {transferred_params}."
            )
        if remaining_params != CT_SSL_EXPECTED_REMAINING_RANDOM_PARAMS:
            raise ValueError(
                f"Expected {CT_SSL_EXPECTED_REMAINING_RANDOM_PARAMS} fresh random params, got {remaining_params}."
            )

    encoder_fp_after = _state_dict_fingerprint({k: loaded[k] for k in mapped_tensors})
    return {
        "transfer_version": CT_SSL_INIT_V2_VERSION,
        "experiment_label": "CT-to-MRI encoder transfer with declared 1-to-4-channel adaptation",
        "source_checkpoint": file_info,
        "restricted_weights_only_load": True,
        "upstream_checkpoint_top_keys": upstream_top_keys,
        "upstream_epoch_ignored": True,
        "upstream_optimizer_ignored": True,
        "source_state_tensors": len(source),
        "excluded_source_tensors": sorted(excluded_seen),
        "exact_shape_matches": len(exact_shape_matches),
        "adapted_tensors": adapted_tensors,
        "patch_embed_bias_copied_unchanged": True,
        "encoder_state_tensors_loaded": len(mapped_tensors),
        "non_encoder_state_tensors_unchanged": len(non_encoder_after),
        "strict_complete_state_load_passed": True,
        "all_encoder_tensors_verified_exact": True,
        "non_encoder_fingerprint_before": non_encoder_fp_before,
        "non_encoder_fingerprint_after": non_encoder_fp_after,
        "non_encoder_bit_identical": True,
        "encoder_fingerprint_after": encoder_fp_after,
        "total_parameters": int(total_params),
        "transferred_encoder_parameters": int(transferred_params),
        "transferred_fraction": round(float(transferred_params) / float(total_params), 6),
        "remaining_fresh_random_parameters": int(remaining_params),
        "fully_pretrained": False,
        "certified_leakage_free": False,
    }


def verify_ct_ssl_non_encoder_parity_vs_scratch_v2(
    ct_ssl_model: nn.Module,
    *,
    arch_config: SwinUNETRArchConfigV2,
    seed: int = SWIN_UNETR_DEFAULT_SEED,
    strict_monai_pin: bool = False,
) -> Dict[str, Any]:
    """
    Independently instantiate a fresh same-seed scratch SwinUNETR baseline and
    verify that EVERY CNN branch, bottleneck, decoder, and output-layer tensor
    in ``ct_ssl_model`` is bit-for-bit identical to the fresh baseline, while
    encoder tensors differ.
    """
    scratch_model, _ = build_swin_unetr_v2(arch_config, seed=seed, strict_monai_pin=strict_monai_pin)
    s_sd = scratch_model.state_dict()
    c_sd = ct_ssl_model.state_dict()

    non_enc_keys = sorted(k for k in s_sd if not k.startswith("swinViT."))
    enc_keys = sorted(k for k in s_sd if k.startswith("swinViT."))

    mismatched_non_enc = [
        k for k in non_enc_keys if not torch.equal(s_sd[k].detach().cpu(), c_sd[k].detach().cpu())
    ]
    if mismatched_non_enc:
        raise RuntimeError(
            f"Non-encoder parity vs scratch baseline FAILED on {len(mismatched_non_enc)} tensors: "
            f"{mismatched_non_enc[:5]}"
        )

    n_enc_changed = sum(
        1 for k in enc_keys if not torch.equal(s_sd[k].detach().cpu(), c_sd[k].detach().cpu())
    )
    if n_enc_changed == 0:
        raise RuntimeError("No encoder tensors changed relative to fresh scratch initialization.")

    scratch_non_enc_fp = _state_dict_fingerprint({k: s_sd[k] for k in non_enc_keys})
    ct_ssl_non_enc_fp = _state_dict_fingerprint({k: c_sd[k] for k in non_enc_keys})
    assert scratch_non_enc_fp == ct_ssl_non_enc_fp

    del scratch_model
    return {
        "verified": True,
        "seed": int(seed),
        "n_non_encoder_tensors_verified_identical": len(non_enc_keys),
        "non_encoder_fingerprint": ct_ssl_non_enc_fp,
        "n_encoder_tensors_total": len(enc_keys),
        "n_encoder_tensors_changed_vs_scratch": int(n_enc_changed),
    }


# ══════════════════════════════════════════════════════════════════════════════
# 3. SAMPLING-PLAN PARITY & IMMUTABLE EXPERIMENT CONTRACT
# ══════════════════════════════════════════════════════════════════════════════

def build_ct_ssl_initialization_contract_v2(
    *,
    expected_sha256: str = CT_SSL_EXPECTED_SHA256,
    strict_official_counts: bool = True,
) -> Dict[str, Any]:
    """
    Canonical machine-independent initialization contract embedded in checkpoint
    configs and validated on resume so scratch and CT-SSL runs can never cross-resume.
    """
    return {
        "mode": CT_SSL_INIT_MODE,
        "experiment_label": "CT-to-MRI encoder transfer with declared 1-to-4-channel adaptation",
        "source_artifact": CT_SSL_OFFICIAL_ASSET_NAME,
        "source_publisher": CT_SSL_OFFICIAL_PUBLISHER,
        "source_release_tag": CT_SSL_OFFICIAL_RELEASE_TAG,
        "source_asset_id": CT_SSL_OFFICIAL_ASSET_ID,
        "source_checkpoint_sha256": str(expected_sha256),
        "audit_commit_sha": CT_SSL_AUDIT_COMMIT_SHA,
        "channel_adaptation_policy": CT_SSL_CHANNEL_ADAPTATION_POLICY,
        "excluded_source_keys": sorted(CT_SSL_EXCLUDED_SOURCE_KEYS),
        "strict_official_counts": bool(strict_official_counts),
        "transferred_encoder_parameters": CT_SSL_EXPECTED_TRANSFERRED_PARAMS if strict_official_counts else None,
        "remaining_fresh_random_parameters": CT_SSL_EXPECTED_REMAINING_RANDOM_PARAMS if strict_official_counts else None,
        "fresh_optimizer_scheduler_scaler": True,
        "encoder_frozen": False,
        "inference_tta_enabled": False,
        "fully_pretrained": False,
        "certified_leakage_free": False,
    }


def build_ct_ssl_swin_unetr_config_v2(
    *,
    run_id: str = CT_SSL_DEFAULT_RUN_ID,
    pilot_label: str = CT_SSL_DEFAULT_LABEL,
    run_training: bool = False,
    num_workers: int = 2,
    pin_memory: bool = True,
    cache_mode: str = "disk",
    model_preset: str = "swin_unetr_f48",
    use_amp: bool = True,
    max_epochs: int = 50,
    samples_per_epoch: Optional[int] = None,
    val_every_n_epochs: int = 2,
    val_n_bootstrap: int = 500,
    seed: int = SWIN_UNETR_DEFAULT_SEED,
    **extra_overrides: Any,
) -> SwinUNETRFold0ConfigV2:
    """
    Build the exact single-variable Fold 0 config matching the frozen scratch
    SwinUNETR baseline on every hyperparameter, seed, split, loss, schedule,
    early-stopping rule, and ordinary single-view inference policy.
    """
    return SwinUNETRFold0ConfigV2(
        run_id=run_id,
        pilot_label=pilot_label,
        is_development_baseline=False,
        fold=0,
        outer_test_locked=True,
        run_training=run_training,
        model_preset=model_preset,
        pretrained_weights=None,  # Scratch guard stays intact; transfer is applied via explicit audited hook
        use_checkpoint=True,
        batch_size=1,
        grad_accum_steps=1,
        max_epochs=max_epochs,
        samples_per_epoch=samples_per_epoch,
        val_every_n_epochs=val_every_n_epochs,
        optimizer_name="AdamW",
        lr=1e-4,
        weight_decay=1e-4,
        grad_clip_norm=1.0,
        scheduler_name="CosineAnnealingLR",
        eta_min=1e-6,
        use_amp=use_amp,
        seed=seed,
        num_workers=num_workers,
        pin_memory=pin_memory,
        cache_mode=cache_mode,
        early_stopping_enabled=True,
        early_stopping_patience=5,
        early_stopping_min_delta=0.002,
        sw_overlap=0.5,
        sw_blend_mode="gaussian",
        sw_batch_size=1,
        val_n_bootstrap=val_n_bootstrap,
        **extra_overrides,
    )


def verify_ct_ssl_sampling_plan_parity_v2(
    *,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    fold: int = 0,
    seed: int = SWIN_UNETR_DEFAULT_SEED,
    max_epochs: int = 50,
    samples_per_epoch: Optional[int] = None,
    scratch_epoch_history_path: Optional[Path] = None,
    train_case_dicts_override: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Verify exact epoch-by-epoch ``PatientBalancedScanSamplerV2`` sampling-plan
    SHA-256 parity between the CT-SSL experiment and the fresh scratch baseline
    (and optionally against the recovered scratch baseline ``epoch_history.json``).
    """
    if train_case_dicts_override is not None:
        train_cases = [dict(c) for c in train_case_dicts_override]
    else:
        manifest = load_verified_manifest_v2(manifest_path)
        folds = {int(f["fold"]): f for f in manifest["folds"]}
        if int(fold) not in folds:
            raise ValueError(f"Fold {fold} not in manifest (available: {sorted(folds)}).")
        train_cases = [
            {"case_id": str(cid), "patient_id": parse_case_id(str(cid))[0]}
            for cid in folds[int(fold)]["train_cases"]
        ]

    cfg_s = PatientBalancedSamplerConfigV2(samples_per_epoch=samples_per_epoch, base_seed=int(seed))
    sampler_scratch = PatientBalancedScanSamplerV2(train_cases, config=cfg_s)
    sampler_ct_ssl = PatientBalancedScanSamplerV2(train_cases, config=cfg_s)

    plan_hashes: Dict[int, str] = {}
    for ep in range(int(max_epochs)):
        h_s = hash_sampling_plan_v2(sampler_scratch.plan_epoch(ep))
        h_c = hash_sampling_plan_v2(sampler_ct_ssl.plan_epoch(ep))
        if h_s != h_c:
            raise RuntimeError(f"Sampling plan mismatch at epoch {ep}: scratch={h_s} != ct_ssl={h_c}")
        plan_hashes[ep] = h_c

    scratch_hist_checked = 0
    if scratch_epoch_history_path is not None and Path(scratch_epoch_history_path).is_file():
        hist = json.loads(Path(scratch_epoch_history_path).read_text(encoding="utf-8")).get("history", [])
        for row in hist:
            ep = int(row["epoch"])
            expected_sha = str(row["sampling_plan_sha256"])
            if ep in plan_hashes and plan_hashes[ep] != expected_sha:
                raise RuntimeError(
                    f"Sampling plan parity vs recovered scratch history FAILED at epoch {ep}: "
                    f"live={plan_hashes[ep]} != scratch_recorded={expected_sha}."
                )
            scratch_hist_checked += 1

    return {
        "verified": True,
        "fold": int(fold),
        "seed": int(seed),
        "n_train_scans": len(train_cases),
        "n_epochs_verified": int(max_epochs),
        "epoch_0_sampling_plan_sha256": plan_hashes[0] if 0 in plan_hashes else None,
        "recovered_scratch_history_epochs_verified": scratch_hist_checked,
    }


def _make_ct_ssl_init_hook(
    *,
    pretrained_checkpoint_path: Path,
    arch_config: SwinUNETRArchConfigV2,
    seed: int,
    expected_sha256: str,
    expected_bytes: Optional[int],
    strict_official_counts: bool,
    strict_monai_pin: bool,
    verify_vs_scratch_model: bool = True,
) -> Callable[[nn.Module, Dict[str, Any]], Dict[str, Any]]:
    def _hook(model: nn.Module, model_meta: Dict[str, Any]) -> Dict[str, Any]:
        # Save RNG state so any verification check consumes ZERO training RNG calls
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        try:
            transfer_report = apply_audited_ct_ssl_encoder_init_v2(
                model,
                pretrained_checkpoint_path,
                expected_sha256=expected_sha256,
                expected_bytes=expected_bytes,
                strict_official_counts=strict_official_counts,
            )
            parity_report: Optional[Dict[str, Any]] = None
            if verify_vs_scratch_model:
                parity_report = verify_ct_ssl_non_encoder_parity_vs_scratch_v2(
                    model,
                    arch_config=arch_config,
                    seed=seed,
                    strict_monai_pin=strict_monai_pin,
                )
        finally:
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(cuda_rng)

        model_meta["pretrained_weights"] = {
            "artifact": CT_SSL_OFFICIAL_ASSET_NAME,
            "sha256": transfer_report["source_checkpoint"]["sha256"],
            "channel_adaptation": CT_SSL_CHANNEL_ADAPTATION_POLICY,
            "transferred_encoder_parameters": transfer_report["transferred_encoder_parameters"],
            "remaining_fresh_random_parameters": transfer_report["remaining_fresh_random_parameters"],
            "fully_pretrained": False,
        }
        return {
            "transfer_verification": transfer_report,
            "non_encoder_parity_vs_scratch": parity_report,
        }

    return _hook


def default_ct_ssl_forbidden_roots_v2(output_base: Path) -> List[Path]:
    """Return all prior baseline/pilot directories that CT-SSL outputs must never overlap."""
    base = Path(output_base)
    return [
        base / "swin_unetr_fold0_baseline",
        base / "swin_unetr_fold0_mirror_tta",
        base / "swin_unetr_latest_review",
        base / "swin_unetr_tta_full_kaggle_recovered",
        base / "swin_unetr_results_review",
        base / "swin_unetr_tta_results_review",
        base / "swin_unetr_pretrained_audit",
        base / "nnunet_v2_fold0_pilot",
        base / "nnunet_v2_fold0_pilot_seed2026",
        base / "nnunet_fold0_kaggle_recovered",
        base / "nnunet_seed2026_kaggle_recovered",
        base / "m3a_fold0_pilot",
        base / "m3c_fold0_instancenorm_ablation",
        base / "m3d_fold0_instancenorm_50ep",
        base / "m3e_fold0_instancenorm_cew5_50ep",
        base / "m3f_fold0_instancenorm_cew10_50ep",
    ]


# ══════════════════════════════════════════════════════════════════════════════
# 4. OPT-IN TWO-SCAN PREFLIGHT & CONTROLLED TRAINING RUNNER
# ══════════════════════════════════════════════════════════════════════════════

def run_swin_unetr_ct_ssl_preflight_v2(
    *,
    config: SwinUNETRFold0ConfigV2,
    pretrained_checkpoint_path: Path,
    device: torch.device,
    run_preflight: bool = False,
    n_warmup_steps: int = 1,
    n_timed_steps: int = 3,
    data_dir: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    n_val_scans_probe: int = 2,
    strict_monai_pin: bool = False,
    expected_sha256: str = CT_SSL_EXPECTED_SHA256,
    expected_bytes: Optional[int] = CT_SSL_EXPECTED_BYTES,
    strict_official_counts: bool = True,
    scratch_epoch_history_path: Optional[Path] = None,
    train_case_dicts_override: Optional[Sequence[Mapping[str, Any]]] = None,
    val_case_dicts_override: Optional[Sequence[Mapping[str, Any]]] = None,
    allow_synthetic_override: bool = False,
) -> Dict[str, Any]:
    """
    Opt-in bounded two-scan GPU/CPU preflight for the controlled CT-SSL encoder
    initialization experiment. Disabled by default (``run_preflight=False``).
    """
    init_contract = build_ct_ssl_initialization_contract_v2(
        expected_sha256=expected_sha256,
        strict_official_counts=strict_official_counts,
    )
    if not run_preflight:
        return {
            "preflight_executed": False,
            "reason": "run_preflight is False (explicit opt-in required).",
            "initialization_contract": init_contract,
            "provenance_and_license": CT_SSL_PROVENANCE_AND_LICENSE_EVIDENCE_V2,
        }

    sampling_parity = verify_ct_ssl_sampling_plan_parity_v2(
        manifest_path=manifest_path,
        fold=config.fold,
        seed=config.seed,
        max_epochs=config.max_epochs,
        samples_per_epoch=config.samples_per_epoch,
        scratch_epoch_history_path=scratch_epoch_history_path,
        train_case_dicts_override=train_case_dicts_override,
    )

    arch_cfg = config.resolved_arch_config()
    init_hook = _make_ct_ssl_init_hook(
        pretrained_checkpoint_path=Path(pretrained_checkpoint_path),
        arch_config=arch_cfg,
        seed=config.seed,
        expected_sha256=expected_sha256,
        expected_bytes=expected_bytes,
        strict_official_counts=strict_official_counts,
        strict_monai_pin=strict_monai_pin,
        verify_vs_scratch_model=True,
    )
    ckpt_bytes = int(Path(pretrained_checkpoint_path).stat().st_size)

    report = run_swin_unetr_t4_preflight_v2(
        config=config,
        device=device,
        n_warmup_steps=n_warmup_steps,
        n_timed_steps=n_timed_steps,
        data_dir=data_dir,
        cache_dir=cache_dir,
        manifest_path=manifest_path,
        n_val_scans_probe=n_val_scans_probe,
        strict_monai_pin=strict_monai_pin,
        model_init_hook=init_hook,
        extra_storage_bytes=ckpt_bytes,
        val_case_dicts_override=val_case_dicts_override,
        allow_synthetic_override=allow_synthetic_override,
    )
    report["preflight_executed"] = True
    report["ct_ssl_version"] = CT_SSL_INIT_V2_VERSION
    report["initialization_contract"] = init_contract
    report["sampling_plan_parity"] = sampling_parity
    report["source_checkpoint_storage_mb"] = round(ckpt_bytes / (1024**2), 2)
    report["provenance_and_license"] = CT_SSL_PROVENANCE_AND_LICENSE_EVIDENCE_V2
    return report


def run_swin_unetr_fold0_ct_ssl_v2(
    *,
    config: SwinUNETRFold0ConfigV2,
    pretrained_checkpoint_path: Path,
    data_dir: Path,
    run_dir: Path,
    cache_dir: Path,
    device: torch.device,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    forbidden_roots: Optional[Sequence[Path]] = None,
    resume_from: Optional[Path] = None,
    resume_from_run_dir: Optional[Path] = None,
    auto_resume_last: bool = True,
    max_epochs_this_session: Optional[int] = None,
    verbose_epoch_log: bool = True,
    strict_monai_pin: bool = False,
    expected_sha256: str = CT_SSL_EXPECTED_SHA256,
    expected_bytes: Optional[int] = CT_SSL_EXPECTED_BYTES,
    strict_official_counts: bool = True,
    scratch_epoch_history_path: Optional[Path] = None,
    train_case_dicts_override: Optional[Sequence[Mapping[str, Any]]] = None,
    val_case_dicts_override: Optional[Sequence[Mapping[str, Any]]] = None,
    allow_synthetic_override: bool = False,
) -> Dict[str, Any]:
    """
    Execute the controlled CT-SSL encoder-initialized SwinUNETR Fold 0 training
    experiment by reusing ``run_swin_unetr_fold0_baseline_v2`` and its full
    crash-recovery/checkpointing stack.

    Honors ``config.run_training=False`` strictly by default.
    """
    init_contract = build_ct_ssl_initialization_contract_v2(
        expected_sha256=expected_sha256,
        strict_official_counts=strict_official_counts,
    )
    run_dir = Path(run_dir)
    roots_to_check = (
        list(forbidden_roots)
        if forbidden_roots is not None
        else default_ct_ssl_forbidden_roots_v2(run_dir.parent)
    )
    isolation = verify_swin_unetr_output_isolation_v2(
        output_dir=run_dir,
        forbidden_roots=roots_to_check,
    )

    if not config.run_training:
        cfg_out = config.to_dict()
        cfg_out["initialization"] = dict(init_contract)
        return {
            "training_executed": False,
            "reason": "SwinUNETRFold0ConfigV2.run_training is False (explicit opt-in required).",
            "output_isolation": isolation,
            "config": cfg_out,
            "provenance_and_license": CT_SSL_PROVENANCE_AND_LICENSE_EVIDENCE_V2,
        }

    sampling_parity = verify_ct_ssl_sampling_plan_parity_v2(
        manifest_path=manifest_path,
        fold=config.fold,
        seed=config.seed,
        max_epochs=config.max_epochs,
        samples_per_epoch=config.samples_per_epoch,
        scratch_epoch_history_path=scratch_epoch_history_path,
        train_case_dicts_override=train_case_dicts_override,
    )

    arch_cfg = config.resolved_arch_config()
    init_hook = _make_ct_ssl_init_hook(
        pretrained_checkpoint_path=Path(pretrained_checkpoint_path),
        arch_config=arch_cfg,
        seed=config.seed,
        expected_sha256=expected_sha256,
        expected_bytes=expected_bytes,
        strict_official_counts=strict_official_counts,
        strict_monai_pin=strict_monai_pin,
        verify_vs_scratch_model=True,
    )

    res = run_swin_unetr_fold0_baseline_v2(
        config=config,
        data_dir=data_dir,
        run_dir=run_dir,
        cache_dir=cache_dir,
        device=device,
        manifest_path=manifest_path,
        resume_from=resume_from,
        resume_from_run_dir=resume_from_run_dir,
        auto_resume_last=auto_resume_last,
        max_epochs_this_session=max_epochs_this_session,
        verbose_epoch_log=verbose_epoch_log,
        strict_monai_pin=strict_monai_pin,
        model_init_hook=init_hook,
        initialization_config_override=init_contract,
        train_case_dicts_override=train_case_dicts_override,
        val_case_dicts_override=val_case_dicts_override,
        allow_synthetic_override=allow_synthetic_override,
    )
    res["output_isolation"] = isolation
    res["sampling_plan_parity"] = sampling_parity
    res["provenance_and_license"] = CT_SSL_PROVENANCE_AND_LICENSE_EVIDENCE_V2
    _write_json_atomic(
        run_dir / "ct_ssl_experiment_verification.json",
        {
            "ct_ssl_version": CT_SSL_INIT_V2_VERSION,
            "initialization_contract": init_contract,
            "output_isolation": isolation,
            "sampling_plan_parity": sampling_parity,
            "model_init_hook_report": res.get("run_metadata", {}).get("model_metadata", {}).get("model_init_hook_report"),
            "scratch_baseline_reference": SCRATCH_BASELINE_REFERENCE_V2,
            "provenance_and_license": CT_SSL_PROVENANCE_AND_LICENSE_EVIDENCE_V2,
        },
    )
    return res


def build_ct_ssl_experiment_protocol_spec_v2(
    config: Optional[SwinUNETRFold0ConfigV2] = None,
) -> Dict[str, Any]:
    """Return structured protocol, provenance, and single-variable diff spec."""
    cfg = config or build_ct_ssl_swin_unetr_config_v2()
    cfg_d = cfg.to_dict()
    cfg_d["initialization"] = build_ct_ssl_initialization_contract_v2()
    return {
        "protocol_version": CT_SSL_INIT_V2_VERSION,
        "experiment_label": "CT-to-MRI encoder transfer with declared 1-to-4-channel adaptation",
        "hypothesis_statement": (
            "Tests whether initializing only the SwinUNETR transformer encoder (8,063,154 / 62,192,039 "
            "parameters = 12.965%) from the audited CT self-supervised checkpoint model_swinvit.pt "
            "with 1->4 channel averaging (repeat/4, bias unchanged) changes Fold 0 inner-validation "
            "segmentation performance vs. the frozen scratch reference (0.6581058633). Improvement is "
            "a hypothesis, not an expected result."
        ),
        "single_variable_change": {
            "changed": (
                "swinViT.* encoder tensors (126 state tensors, 8,063,154 params) initialized from "
                "audited model_swinvit.pt with repeat(1,4,1,1,1)/4.0 on patch_embed.proj.weight and "
                "bias copied unchanged."
            ),
            "unchanged_verified": [
                "All 33 non-encoder state tensors (54,128,885 params: CNN branches, bottleneck, decoder, output head) bit-identical to seed 20260501 fresh init",
                "Architecture (monai==1.5.2, swin_unetr_f48, use_v2=False, use_checkpoint=True, 62,192,039 params)",
                "Seed 20260501 & Fold 0 patient-grouped split (118 train / 41 inner val / 41 locked outer test)",
                "Preprocessing, PatientBalancedScanSamplerV2 sampling plan, 128^3 patching, conservative 3D augmentation",
                "Unweighted 5-class SoftmaxDiceCELossV2",
                "Fresh AdamW(lr=1e-4, wd=1e-4), fresh CosineAnnealingLR(T_max=50, eta_min=1e-6), fresh GradScaler (AMP)",
                "Max 50 epochs (5,900 updates), val every 2 epochs, early stopping (patience=5, min_delta=0.002)",
                "Primary selection metric (patient-averaged primary_macro_4.dice_all) & per-epoch recovery",
                "Ordinary single-view sliding-window inference (128^3, overlap=0.5, Gaussian blend; NO TTA)",
                "Explicitly excluded: NO TTA, NO encoder freezing, NO postprocessing, NO new losses, NO LR changes",
            ],
        },
        "scratch_baseline_reference": SCRATCH_BASELINE_REFERENCE_V2,
        "provenance_and_license": CT_SSL_PROVENANCE_AND_LICENSE_EVIDENCE_V2,
        "dataset_provenance": DATASET_PROVENANCE_DISCLOSURE_V2,
        "config": cfg_d,
        "pipeline_comparison": build_swin_unetr_pipeline_comparison_spec_v2(cfg),
    }


__all__ = [
    "CT_SSL_ARTIFACT_REPO_COMMIT",
    "CT_SSL_AUDIT_COMMIT_SHA",
    "CT_SSL_CHANNEL_ADAPTATION_POLICY",
    "CT_SSL_DEFAULT_LABEL",
    "CT_SSL_DEFAULT_OUTPUT_SUBDIR",
    "CT_SSL_DEFAULT_RUN_ID",
    "CT_SSL_EXCLUDED_SOURCE_KEYS",
    "CT_SSL_EXPECTED_BYTES",
    "CT_SSL_EXPECTED_ENCODER_STATE_TENSORS",
    "CT_SSL_EXPECTED_EXACT_MATCH_COUNT",
    "CT_SSL_EXPECTED_NON_ENCODER_STATE_TENSORS",
    "CT_SSL_EXPECTED_REMAINING_RANDOM_PARAMS",
    "CT_SSL_EXPECTED_SHA256",
    "CT_SSL_EXPECTED_SOURCE_TENSOR_COUNT",
    "CT_SSL_EXPECTED_TRANSFERRED_FRACTION",
    "CT_SSL_EXPECTED_TRANSFERRED_PARAMS",
    "CT_SSL_INIT_MODE",
    "CT_SSL_INIT_V2_VERSION",
    "CT_SSL_OFFICIAL_ASSET_ID",
    "CT_SSL_OFFICIAL_ASSET_NAME",
    "CT_SSL_OFFICIAL_DOWNLOAD_URL",
    "CT_SSL_OFFICIAL_PUBLISHER",
    "CT_SSL_OFFICIAL_RELEASE_TAG",
    "CT_SSL_PATCH_EMBED_BIAS_KEY",
    "CT_SSL_PATCH_EMBED_WEIGHT_KEY",
    "CT_SSL_PROVENANCE_AND_LICENSE_EVIDENCE_V2",
    "CT_SSL_SOURCE_REPO_COMMIT",
    "SCRATCH_BASELINE_REFERENCE_V2",
    "apply_audited_ct_ssl_encoder_init_v2",
    "build_ct_ssl_experiment_protocol_spec_v2",
    "build_ct_ssl_initialization_contract_v2",
    "build_ct_ssl_swin_unetr_config_v2",
    "default_ct_ssl_forbidden_roots_v2",
    "ensure_audited_ct_ssl_checkpoint_v2",
    "evaluate_swin_unetr_best_and_last_v2",
    "run_swin_unetr_ct_ssl_preflight_v2",
    "run_swin_unetr_fold0_ct_ssl_v2",
    "stage_swin_unetr_resumed_run_dir_v2",
    "verify_audited_ct_ssl_checkpoint_file_v2",
    "verify_ct_ssl_non_encoder_parity_vs_scratch_v2",
    "verify_ct_ssl_sampling_plan_parity_v2",
]
