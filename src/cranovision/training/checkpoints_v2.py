"""
CranioVision Milestone 2C.2 — Deterministic Checkpoint Save/Load & Resume
Verification (v2).

Isolated from legacy ``src/cranovision/training/trainer.py``.
Preserves training state for checkpoint save/load:
  - model state_dict
  - optimizer state_dict
  - optional LR scheduler state_dict
  - optional AMP GradScaler state_dict
  - step & epoch counters
  - Python ``random``, NumPy, PyTorch CPU, and CUDA RNG states
  - ``PatientBalancedScanSamplerV2`` state (epoch, base_seed, samples_per_epoch)
  - model/loss/preprocessing/sampling/augmentation configurations
  - exact git commit SHA, dirty/untracked status, source SHA-256 fingerprints,
    approved manifest ID, and ``manifest_structure_sha256``

Scope boundary of current verification:
  ``verify_checkpoint_resume_equivalence_v2()`` proves **fixed-batch next-update
  equivalence** (eval logits before/after, next-step loss, updated parameters,
  and Python/NumPy/CPU/CUDA RNG state) plus **sampler epoch restoration**.
  It does **NOT** prove mid-epoch DataLoader resume continuity (next-case,
  per-sample seed, or mid-epoch cursor resumption); do not claim mid-epoch
  DataLoader resume until cursor/next-case continuity is implemented and tested.
"""
from __future__ import annotations

import copy
import os
import random
import subprocess
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from ..data.labels_v2 import LABEL_SCHEMA_VERSION, NUM_CLASSES_V2
from ..data.loaders_v2 import PatientBalancedScanSamplerV2
from ..data.preprocessing_v2 import MODALITY_ORDER_V2
from .runtime_checks_v2 import get_git_provenance_v2

CHECKPOINT_SCHEMA_VERSION_V2 = "cranovision_ckpt_v2.0.0"


def get_git_commit_sha(repo_root: Optional[Path] = None) -> str:
    """Return current HEAD commit SHA, or ``'unknown'`` if git is unavailable."""
    cwd = str(repo_root) if repo_root is not None else str(Path(__file__).resolve().parents[3])
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def capture_rng_state_v2() -> Dict[str, Any]:
    """Capture Python, NumPy, PyTorch CPU, and PyTorch CUDA RNG states."""
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_cuda": (
            [s.clone() for s in torch.cuda.get_rng_state_all()]
            if torch.cuda.is_available()
            else None
        ),
    }
    return state


def restore_rng_state_v2(rng_state: Mapping[str, Any]) -> None:
    """Restore Python, NumPy, PyTorch CPU, and (when available) CUDA RNG states."""
    random.setstate(rng_state["python"])
    np.random.set_state(rng_state["numpy"])
    cpu_state = torch.as_tensor(rng_state["torch_cpu"]).detach().cpu().to(dtype=torch.uint8)
    torch.set_rng_state(cpu_state)
    cuda_states = rng_state.get("torch_cuda")
    if cuda_states is not None and torch.cuda.is_available():
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(
                [torch.as_tensor(s).detach().cpu().to(dtype=torch.uint8) for s in cuda_states]
            )


def _capture_sampler_state(sampler: Optional[PatientBalancedScanSamplerV2]) -> Optional[Dict[str, Any]]:
    if sampler is None:
        return None
    return {
        "policy": sampler.config.policy,
        "epoch": int(sampler._epoch),
        "base_seed": int(sampler.config.base_seed),
        "samples_per_epoch": int(sampler.samples_per_epoch),
        "n_patients": len(sampler.patient_ids),
        "n_cases": int(sampler.n_cases),
    }


def _restore_sampler_state(
    sampler: Optional[PatientBalancedScanSamplerV2],
    sampler_state: Optional[Mapping[str, Any]],
) -> None:
    if sampler is None or sampler_state is None:
        return
    if int(sampler.config.base_seed) != int(sampler_state["base_seed"]):
        raise ValueError(
            f"Sampler base_seed mismatch on resume: live={sampler.config.base_seed}, "
            f"checkpoint={sampler_state['base_seed']}."
        )
    sampler.set_epoch(int(sampler_state["epoch"]))


def _extract_model_normalization_summary(model: nn.Module) -> Dict[str, Any]:
    """Summarize actual normalization layers present in a live model for checkpoint guards."""
    n_bn = sum(1 for m in model.modules() if isinstance(m, nn.BatchNorm3d))
    n_in_aff = sum(
        1 for m in model.modules() if isinstance(m, nn.InstanceNorm3d) and bool(getattr(m, "affine", False))
    )
    n_in_nonaff = sum(
        1 for m in model.modules() if isinstance(m, nn.InstanceNorm3d) and not bool(getattr(m, "affine", False))
    )
    n_in_track = sum(
        1 for m in model.modules() if isinstance(m, nn.InstanceNorm3d) and bool(getattr(m, "track_running_stats", False))
    )
    if n_bn > 0 and n_in_aff == 0:
        norm_type = "batch"
        norm_affine = True
        norm_track = True
    elif n_bn == 0 and n_in_aff > 0:
        norm_type = "instance"
        norm_affine = True
        norm_track = bool(n_in_track > 0)
    else:
        norm_type = "custom"
        norm_affine = bool(n_in_aff > 0)
        norm_track = bool(n_bn > 0 or n_in_track > 0)
    return {
        "normalization": norm_type,
        "norm_affine": norm_affine,
        "norm_track_running_stats": norm_track,
        "n_batchnorm3d": int(n_bn),
        "n_instancenorm3d_affine": int(n_in_aff),
        "n_instancenorm3d_nonaffine": int(n_in_nonaff),
    }


def save_checkpoint_v2(
    path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    epoch: int,
    seed: int,
    manifest_id: str,
    manifest_structure_sha256: str,
    config: Mapping[str, Any],
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    sampler: Optional[PatientBalancedScanSamplerV2] = None,
    git_commit: Optional[str] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> Path:
    """
    Atomically save a v2 training checkpoint containing full model, optimizer,
    scheduler/scaler, step/epoch, RNG, sampler, normalization metadata,
    configuration, commit, and manifest provenance metadata.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    provenance = get_git_provenance_v2()
    norm_meta = _extract_model_normalization_summary(model)
    payload: Dict[str, Any] = {
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION_V2,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit if git_commit is not None else provenance["git_commit"],
        "code_provenance": provenance,
        "label_schema_version": LABEL_SCHEMA_VERSION,
        "in_channels": len(MODALITY_ORDER_V2),
        "out_channels": NUM_CLASSES_V2,
        "normalization": norm_meta["normalization"],
        "normalization_metadata": norm_meta,
        "manifest_id": str(manifest_id),
        "manifest_structure_sha256": str(manifest_structure_sha256),
        "seed": int(seed),
        "step": int(step),
        "epoch": int(epoch),
        "config": dict(config),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "rng_state": capture_rng_state_v2(),
        "sampler_state": _capture_sampler_state(sampler),
        "extra": dict(extra) if extra is not None else {},
    }

    token = f"{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:10]}"
    tmp_path = path.parent / f".{path.name}.{token}.tmp"
    try:
        torch.save(payload, str(tmp_path))
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return path


def load_checkpoint_v2(
    path: Path,
    *,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    sampler: Optional[PatientBalancedScanSamplerV2] = None,
    restore_rng: bool = True,
    map_location: Any = "cpu",
    expected_manifest_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Load and validate a v2 checkpoint, restoring model, optimizer, optional
    scheduler/scaler, sampler, and RNG states.
    """
    path = Path(path)
    # Full training checkpoints store Python/NumPy RNG tuples alongside tensors,
    # so trusted local checkpoints are loaded with weights_only=False.
    ckpt = torch.load(str(path), map_location=map_location, weights_only=False)
    if not isinstance(ckpt, Mapping):
        raise ValueError(f"Invalid checkpoint object in {path}: expected mapping.")
    if ckpt.get("checkpoint_schema_version") != CHECKPOINT_SCHEMA_VERSION_V2:
        raise ValueError(
            f"Unsupported checkpoint schema {ckpt.get('checkpoint_schema_version')!r}; "
            f"expected {CHECKPOINT_SCHEMA_VERSION_V2!r}."
        )
    if int(ckpt.get("out_channels", -1)) != NUM_CLASSES_V2 or int(ckpt.get("in_channels", -1)) != len(MODALITY_ORDER_V2):
        raise ValueError(
            f"Checkpoint channel contract mismatch: in={ckpt.get('in_channels')}, out={ckpt.get('out_channels')}; "
            f"expected in={len(MODALITY_ORDER_V2)}, out={NUM_CLASSES_V2}."
        )
    if expected_manifest_sha256 is not None and ckpt.get("manifest_structure_sha256") != expected_manifest_sha256:
        raise ValueError(
            f"Checkpoint manifest_structure_sha256={ckpt.get('manifest_structure_sha256')!r} "
            f"does not match expected {expected_manifest_sha256!r}."
        )

    # Validate normalization compatibility BEFORE loading weights (backward compatible with M3A BatchNorm ckpts)
    live_norm = _extract_model_normalization_summary(model)
    ckpt_norm_meta = ckpt.get("normalization_metadata")
    if ckpt_norm_meta is None:
        # Legacy v2 checkpoints without explicit normalization_metadata were BatchNorm3d
        ckpt_arch = (ckpt.get("config") or {}).get("model_architecture") or {}
        ckpt_norm_type = str(ckpt.get("normalization") or ckpt_arch.get("normalization") or "batch")
        ckpt_norm_affine = bool(ckpt_arch.get("norm_affine", True))
        ckpt_norm_track = bool(ckpt_arch.get("norm_track_running_stats", ckpt_norm_type == "batch"))
    else:
        ckpt_norm_type = str(ckpt_norm_meta.get("normalization"))
        ckpt_norm_affine = bool(ckpt_norm_meta.get("norm_affine"))
        ckpt_norm_track = bool(ckpt_norm_meta.get("norm_track_running_stats"))

    if (
        live_norm["normalization"] != "custom"
        and (
            ckpt_norm_type != live_norm["normalization"]
            or ckpt_norm_affine != live_norm["norm_affine"]
            or ckpt_norm_track != live_norm["norm_track_running_stats"]
        )
    ):
        raise ValueError(
            "Checkpoint normalization mismatch: "
            f"checkpoint=(normalization={ckpt_norm_type!r}, affine={ckpt_norm_affine}, "
            f"track_running_stats={ckpt_norm_track}) != "
            f"live_model=(normalization={live_norm['normalization']!r}, affine={live_norm['norm_affine']}, "
            f"track_running_stats={live_norm['norm_track_running_stats']}). "
            "Refusing to load incompatible normalization weights; use a matching architecture or separate run_dir."
        )

    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if scaler is not None and ckpt.get("scaler_state_dict") is not None:
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    if sampler is not None and ckpt.get("sampler_state") is not None:
        _restore_sampler_state(sampler, ckpt["sampler_state"])
    if restore_rng and ckpt.get("rng_state") is not None:
        restore_rng_state_v2(ckpt["rng_state"])

    return dict(ckpt)


def verify_checkpoint_resume_equivalence_v2(
    *,
    checkpoint_path: Path,
    model_factory: Callable[[], nn.Module],
    optimizer_factory: Callable[[nn.Module], torch.optim.Optimizer],
    scheduler_factory: Optional[Callable[[torch.optim.Optimizer], Any]],
    loss_fn: nn.Module,
    live_model: nn.Module,
    live_optimizer: torch.optim.Optimizer,
    live_scheduler: Optional[Any],
    live_scaler: Optional[Any],
    live_sampler: Optional[PatientBalancedScanSamplerV2],
    batch_image: torch.Tensor,
    batch_label: torch.Tensor,
    step: int,
    epoch: int,
    seed: int,
    manifest_id: str,
    manifest_structure_sha256: str,
    config: Mapping[str, Any],
    device: torch.device,
    use_amp: bool = False,
    eval_logits_atol: float = 1e-5,
    next_loss_atol: float = 1e-5,
    next_param_atol: float = 1e-4,
    next_logits_atol: float = 1e-4,
) -> Dict[str, Any]:
    """
    Verify checkpoint save/load and resumed training equivalence against an
    uninterrupted reference step:
      1. Save checkpoint from live state at ``step``.
      2. Run uninterrupted reference: eval prediction on ``batch_image`` + one
         training step + RNG probe.
      3. Build fresh model/optimizer/scheduler/scaler, load checkpoint, and run
         the identical eval prediction + resumed training step + RNG probe.
      4. Compare predictions before step, next-step loss, updated parameters,
         post-step predictions, and RNG draws within documented tolerances.
    """
    use_amp_eff = bool(use_amp and device.type == "cuda")
    x = batch_image.to(device)
    y = batch_label.to(device)

    # 1. Save checkpoint from current live state
    saved_path = save_checkpoint_v2(
        checkpoint_path,
        model=live_model,
        optimizer=live_optimizer,
        scheduler=live_scheduler,
        scaler=live_scaler,
        sampler=live_sampler,
        step=step,
        epoch=epoch,
        seed=seed,
        manifest_id=manifest_id,
        manifest_structure_sha256=manifest_structure_sha256,
        config=config,
    )

    def _run_eval_and_one_step(
        mdl: nn.Module,
        opt: torch.optim.Optimizer,
        sched: Optional[Any],
        scl: Optional[Any],
    ) -> Tuple[torch.Tensor, float, Dict[str, torch.Tensor], torch.Tensor, Tuple[float, float, float]]:
        mdl.eval()
        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=use_amp_eff):
                logits_before = mdl(x).detach().float().cpu()

        mdl.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp_eff):
            logits_train = mdl(x)
            loss = loss_fn(logits_train, y)
        if scl is not None and use_amp_eff:
            scl.scale(loss).backward()
            scl.step(opt)
            scl.update()
        else:
            loss.backward()
            opt.step()
        if sched is not None:
            sched.step()

        mdl.eval()
        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=use_amp_eff):
                logits_after = mdl(x).detach().float().cpu()
        params_after = {k: v.detach().float().cpu().clone() for k, v in mdl.named_parameters()}
        cuda_rand = float(torch.rand(1, device=device).item()) if device.type == "cuda" else 0.0
        rng_probe = (
            float(random.random()),
            float(np.random.random()),
            float(torch.rand(1).item()),
            cuda_rand,
        )
        return logits_before, float(loss.detach().item()), params_after, logits_after, rng_probe

    # 2. Uninterrupted reference step + 3. Fresh resumed step
    # Enable deterministic cuDNN kernels during equivalence comparison so CUDA
    # 3D Conv/ConvTranspose atomicAdd jitter does not mask true state fidelity,
    # then restore the caller's original cuDNN flags.
    prev_cudnn_det = bool(torch.backends.cudnn.deterministic)
    prev_cudnn_bench = bool(torch.backends.cudnn.benchmark)
    if device.type == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    try:
        expected_sampler_epoch = int(live_sampler._epoch) if live_sampler is not None else None
        ref_lb, ref_loss, ref_params, ref_la, ref_rng = _run_eval_and_one_step(
            live_model, live_optimizer, live_scheduler, live_scaler
        )

        # 3. Fresh resumed state from checkpoint
        res_model = model_factory().to(device)
        res_opt = optimizer_factory(res_model)
        res_sched = scheduler_factory(res_opt) if scheduler_factory is not None else None
        res_scaler = torch.amp.GradScaler("cuda", enabled=use_amp_eff) if (live_scaler is not None and use_amp_eff) else None
        res_sampler = copy.deepcopy(live_sampler) if live_sampler is not None else None
        if res_sampler is not None:
            res_sampler.set_epoch(expected_sampler_epoch + 999)  # mutate before load to prove restoration

        ckpt = load_checkpoint_v2(
            saved_path,
            model=res_model,
            optimizer=res_opt,
            scheduler=res_sched,
            scaler=res_scaler,
            sampler=res_sampler,
            restore_rng=True,
            map_location=device,
            expected_manifest_sha256=manifest_structure_sha256,
        )
        sampler_epoch_restored = (
            True if res_sampler is None else (int(res_sampler._epoch) == int(expected_sampler_epoch))
        )

        res_lb, res_loss, res_params, res_la, res_rng = _run_eval_and_one_step(
            res_model, res_opt, res_sched, res_scaler
        )
    finally:
        if device.type == "cuda":
            torch.backends.cudnn.deterministic = prev_cudnn_det
            torch.backends.cudnn.benchmark = prev_cudnn_bench

    max_diff_lb = float((ref_lb - res_lb).abs().max().item())
    diff_loss = abs(ref_loss - res_loss)
    max_diff_param = max(
        float((ref_params[k] - res_params[k]).abs().max().item()) for k in ref_params
    )
    max_diff_la = float((ref_la - res_la).abs().max().item())
    rng_exact = (ref_rng == res_rng)

    passed = bool(
        max_diff_lb <= eval_logits_atol
        and diff_loss <= next_loss_atol
        and max_diff_param <= next_param_atol
        and max_diff_la <= next_logits_atol
        and rng_exact
        and sampler_epoch_restored
        and int(ckpt["step"]) == int(step)
        and int(ckpt["epoch"]) == int(epoch)
    )

    return {
        "all_passed": passed,
        "verification_scope": "fixed_batch_next_update_and_sampler_epoch_only",
        "mid_epoch_dataloader_cursor_verified": False,
        "scope_note": (
            "Proves fixed-batch next-update equivalence (pre/post eval logits, next-step loss, "
            "updated parameters, RNG state) and PatientBalancedScanSamplerV2 epoch restoration only; "
            "does NOT verify mid-epoch DataLoader next-case/seed/cursor continuity."
        ),
        "checkpoint_path": str(saved_path),
        "checkpoint_bytes": int(saved_path.stat().st_size),
        "checkpoint_schema_version": ckpt["checkpoint_schema_version"],
        "git_commit": ckpt["git_commit"],
        "git_is_dirty": bool(ckpt.get("code_provenance", {}).get("git_is_dirty", False)),
        "combined_source_sha256": ckpt.get("code_provenance", {}).get("combined_source_sha256"),
        "manifest_id": ckpt["manifest_id"],
        "manifest_structure_sha256": ckpt["manifest_structure_sha256"],
        "saved_step": int(ckpt["step"]),
        "saved_epoch": int(ckpt["epoch"]),
        "max_abs_diff_eval_logits_before": max_diff_lb,
        "abs_diff_next_step_loss": diff_loss,
        "max_abs_diff_params_after_next_step": max_diff_param,
        "max_abs_diff_logits_after_next_step": max_diff_la,
        "rng_state_exact_match": rng_exact,
        "sampler_epoch_restored": sampler_epoch_restored,
        "tolerances": {
            "eval_logits_atol": eval_logits_atol,
            "next_loss_atol": next_loss_atol,
            "next_param_atol": next_param_atol,
            "next_logits_atol": next_logits_atol,
        },
        "ref_next_loss": ref_loss,
        "resumed_next_loss": res_loss,
    }
