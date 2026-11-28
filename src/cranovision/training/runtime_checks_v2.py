"""
CranioVision Milestone 2C.2 — Notebook Runtime Integrity, Stale-Kernel Detection,
Cloud Commit-Pin Enforcement, and Source Provenance Fingerprinting (v2).

Isolated from legacy four-class code. Designed to be lightweight (no heavy
torch/monai imports unless explicitly requested) so both ``dataset_review.ipynb``
and ``milestone2c2_smoke_test_colab_kaggle.ipynb`` can verify kernel freshness
and exact source provenance in their very first executable cell.
"""
from __future__ import annotations

import hashlib
import importlib
import inspect
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

RUNTIME_CHECKS_V2_VERSION = "cranovision_runtime_v2.0.0"
EXPECTED_HD95_PENALTY_MM_V2 = 337.0
EXPECTED_METRICS_V2_VERSION = "cranovision_metrics_v2.0.0"

V2_PROVENANCE_SOURCE_FILES: Tuple[str, ...] = (
    "src/cranovision/data/labels_v2.py",
    "src/cranovision/data/patient_splits.py",
    "src/cranovision/data/preprocessing_v2.py",
    "src/cranovision/data/loaders_v2.py",
    "src/cranovision/training/metrics_v2.py",
    "src/cranovision/training/losses_v2.py",
    "src/cranovision/training/checkpoints_v2.py",
    "src/cranovision/training/runtime_checks_v2.py",
    "src/cranovision/training/smoke_test_v2.py",
    "src/cranovision/training/capacity_check_v2.py",
    "src/cranovision/inference/sliding_window_v2.py",
)

RESTART_KERNEL_INSTRUCTION = (
    'ACTION REQUIRED: "Run All" does NOT restart an existing Jupyter / VS Code Python kernel; '
    "previously imported modules remain cached in sys.modules.\n"
    '-> Click "Restart" (Restart kernel), then run "Run All" in the fresh kernel.'
)

_COMMIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")


class StaleKernelError(RuntimeError):
    """Raised when cached modules in the running kernel are stale or incompatible."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_git(repo_root: Path, args: Sequence[str]) -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", *args],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return out.rstrip("\r\n")
    except Exception:
        return None


def get_git_provenance_v2(
    repo_root: Optional[Path] = None,
    *,
    source_paths: Sequence[str] = V2_PROVENANCE_SOURCE_FILES,
) -> Dict[str, Any]:
    """
    Collect exact code provenance including git HEAD commit, branch, dirty
    tracked files, untracked files (and specifically any dirty/untracked files
    under ``src/`` or ``tests/``), plus per-file and combined SHA-256 source
    fingerprints of the active v2 modules on disk.
    """
    root = Path(repo_root).resolve() if repo_root is not None else Path(__file__).resolve().parents[3]
    git_commit = _run_git(root, ["rev-parse", "HEAD"]) or "unknown"
    git_branch = _run_git(root, ["rev-parse", "--abbrev-ref", "HEAD"]) or "unknown"
    status_raw = _run_git(root, ["status", "--porcelain"])

    dirty_tracked: List[str] = []
    untracked: List[str] = []
    if status_raw is not None:
        for line in status_raw.splitlines():
            if len(line) < 4:
                continue
            xy = line[:2]
            rel = line[3:].strip()
            if xy == "??":
                untracked.append(rel)
            else:
                dirty_tracked.append(rel)

    dirty_tracked.sort()
    untracked.sort()
    src_or_tests_dirty = sorted(
        f for f in (*dirty_tracked, *untracked)
        if f.startswith("src/") or f.startswith("tests/")
    )

    fingerprints: Dict[str, Optional[str]] = {}
    h_combined = hashlib.sha256()
    for rel in sorted(source_paths):
        p = root / rel
        if p.is_file():
            digest = _sha256_file(p)
            fingerprints[rel] = digest
            h_combined.update(f"{rel}:{digest}\n".encode("utf-8"))
        else:
            fingerprints[rel] = None
            h_combined.update(f"{rel}:MISSING\n".encode("utf-8"))

    return {
        "repo_root": str(root),
        "git_commit": git_commit,
        "git_branch": git_branch,
        "git_status_available": status_raw is not None,
        "git_is_dirty": bool(dirty_tracked or untracked),
        "has_dirty_or_untracked_src_or_tests": bool(src_or_tests_dirty),
        "dirty_tracked_files": dirty_tracked,
        "untracked_files": untracked,
        "dirty_or_untracked_in_src_or_tests": src_or_tests_dirty,
        "source_fingerprints": fingerprints,
        "combined_source_sha256": h_combined.hexdigest(),
    }


def validate_cloud_commit_pin_v2(
    runtime: str,
    pinned_commit_sha: Optional[str],
    *,
    actual_commit_sha: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Enforce an explicit git commit SHA pin for cloud runs (Colab / Kaggle).
    Local runs may leave ``pinned_commit_sha=None`` (running from the local
    working tree with full dirty/untracked provenance recorded).
    """
    is_cloud = runtime in ("colab", "kaggle")
    pin_str = None if pinned_commit_sha is None else str(pinned_commit_sha).strip()

    if is_cloud:
        if not pin_str or not _COMMIT_SHA_RE.fullmatch(pin_str):
            raise ValueError(
                f"Cloud runtime ({runtime}) requires an explicit 7-40 character hex PINNED_COMMIT_SHA; "
                f"got {pinned_commit_sha!r}. Set PINNED_COMMIT_SHA to the audited commit SHA before running."
            )
    elif pin_str and not _COMMIT_SHA_RE.fullmatch(pin_str):
        raise ValueError(
            f"PINNED_COMMIT_SHA must be a 7-40 character hex git SHA when provided; got {pinned_commit_sha!r}."
        )

    matched: Optional[bool] = None
    if pin_str and actual_commit_sha and actual_commit_sha != "unknown":
        matched = actual_commit_sha.lower().startswith(pin_str.lower())
        if not matched:
            raise RuntimeError(
                f"Checked-out HEAD commit {actual_commit_sha!r} does not match PINNED_COMMIT_SHA={pin_str!r}."
            )

    return {
        "runtime": runtime,
        "pin_required": is_cloud,
        "pinned_commit_sha": pin_str,
        "actual_commit_sha": actual_commit_sha,
        "commit_pin_verified": bool(matched) if pin_str else (not is_cloud),
    }


def verify_metrics_module_api_v2(
    metrics_mod: Any,
    losses_mod: Any = None,
    *,
    expected_hd95_penalty_mm: float = EXPECTED_HD95_PENALTY_MM_V2,
) -> Dict[str, Any]:
    """
    Strictly verify that the imported ``metrics_v2`` (and optional ``losses_v2``)
    modules match the current Milestone 2C.1+ API and HD95 penalty convention.

    Never hides missing keys with fallback defaults; raises ``StaleKernelError``
    with a clear ``Restart kernel, then Run All`` instruction on any mismatch.
    """
    issues: List[str] = []

    penalty = getattr(metrics_mod, "DEFAULT_HD95_PENALTY_MM", None)
    if penalty is None or abs(float(penalty) - float(expected_hd95_penalty_mm)) > 1e-6:
        issues.append(
            f"metrics_v2.DEFAULT_HD95_PENALTY_MM is {penalty!r}, expected {expected_hd95_penalty_mm!r} "
            "(stale kernel may still hold legacy 374.0 mm value)."
        )

    eval_fn = getattr(metrics_mod, "evaluate_case_v2", None)
    agg_fn = getattr(metrics_mod, "aggregate_cohort_metrics_v2", None)
    if eval_fn is None or agg_fn is None:
        issues.append("metrics_v2 is missing evaluate_case_v2 or aggregate_cohort_metrics_v2.")
    else:
        # Minimal deterministic 2-voxel in-memory probe verifying exact schema keys
        probe_ref = np.zeros((4, 4, 4), dtype=np.uint8)
        probe_ref[1:3, 1:3, 1:3] = 3
        probe_pred = np.zeros((4, 4, 4), dtype=np.uint8)
        probe_pred[1:3, 1:3, 1:3] = 3
        try:
            case_res = eval_fn(probe_pred, probe_ref, case_id="PROBE-0", patient_id="PROBE")
            if "primary_regions" not in case_res or "auxiliary_regions" not in case_res:
                issues.append(
                    f"evaluate_case_v2 returned incompatible keys {sorted(case_res.keys())}; "
                    "expected 'primary_regions' and 'auxiliary_regions'."
                )
            else:
                agg_res = agg_fn([case_res], n_bootstrap=10, seed=0)
                et_sc = agg_res["primary_regions"]["ET"]["state_counts"]
                if "nonempty_pred_rate_on_present_ref" not in et_sc:
                    issues.append(
                        "aggregate_cohort_metrics_v2 state_counts is missing "
                        "'nonempty_pred_rate_on_present_ref' "
                        f"(found keys: {sorted(et_sc.keys())}; stale kernel may hold legacy "
                        "'present_ref_detection_rate')."
                    )
        except Exception as exc:
            issues.append(f"metrics_v2 API probe failed: {type(exc).__name__}: {exc}")

    if losses_mod is not None:
        loss_cls = getattr(losses_mod, "SoftmaxDiceCELossV2", None)
        if loss_cls is None:
            issues.append("losses_v2 is missing SoftmaxDiceCELossV2.")
        else:
            sig = inspect.signature(loss_cls.forward)
            if "valid_mask" not in sig.parameters:
                issues.append(
                    "losses_v2.SoftmaxDiceCELossV2.forward is missing 'valid_mask' parameter."
                )

    if issues:
        detail = "\n".join(f"  - {msg}" for msg in issues)
        raise StaleKernelError(
            "STALE OR INCOMPATIBLE METRICS/LOSS MODULE DETECTED IN RUNNING KERNEL!\n"
            f"Issues:\n{detail}\n\n{RESTART_KERNEL_INSTRUCTION}"
        )

    return {
        "metrics_api_verified": True,
        "metrics_module_file": getattr(metrics_mod, "__file__", None),
        "metrics_version": getattr(metrics_mod, "METRICS_V2_VERSION", None),
        "default_hd95_penalty_mm": float(penalty),
        "losses_module_file": getattr(losses_mod, "__file__", None) if losses_mod is not None else None,
    }


def verify_notebook_runtime_v2(
    repo_root: Path,
    *,
    check_metrics_api: bool = True,
    check_losses_api: bool = False,
    expected_hd95_penalty_mm: float = EXPECTED_HD95_PENALTY_MM_V2,
    modules_to_inspect: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Early notebook runtime consistency guard.

    Verifies:
      1. ``sys.executable``, resolved ``repo_root``, git commit, dirty/untracked
         status, and SHA-256 source fingerprints.
      2. Every inspected module's ``__file__`` resolves inside ``repo_root``
         (rejects accidentally importing an external or stale copy).
      3. Actual ``metrics_v2`` (and optional ``losses_v2``) API keys and
         ``DEFAULT_HD95_PENALTY_MM == 337.0`` without fallback values.

    Raises ``StaleKernelError`` with explicit ``Restart kernel, then Run All``
    instructions if any stale or incompatible state is detected.
    """
    root = Path(repo_root).resolve()
    prov = get_git_provenance_v2(root)

    default_mods = [
        "src.cranovision.data.labels_v2",
        "src.cranovision.data.patient_splits",
        "src.cranovision.training.runtime_checks_v2",
    ]
    if check_metrics_api:
        default_mods.append("src.cranovision.training.metrics_v2")
    if check_losses_api:
        default_mods.append("src.cranovision.training.losses_v2")
    mod_names = list(modules_to_inspect) if modules_to_inspect is not None else default_mods

    imported_paths: Dict[str, str] = {}
    path_issues: List[str] = []
    loaded_mods: Dict[str, Any] = {}

    for name in mod_names:
        mod = importlib.import_module(name)
        loaded_mods[name] = mod
        mod_file = getattr(mod, "__file__", None)
        if not mod_file:
            path_issues.append(f"Module {name!r} has no __file__ path.")
            continue
        mod_path = Path(mod_file).resolve()
        imported_paths[name] = str(mod_path)
        if not mod_path.is_relative_to(root):
            path_issues.append(
                f"Module {name!r} loaded from outside repo_root: {mod_path} (expected under {root})."
            )

    if path_issues:
        detail = "\n".join(f"  - {msg}" for msg in path_issues)
        raise StaleKernelError(
            "INCOMPATIBLE MODULE IMPORT PATHS DETECTED IN RUNNING KERNEL!\n"
            f"Issues:\n{detail}\n\n{RESTART_KERNEL_INSTRUCTION}"
        )

    metrics_check: Optional[Dict[str, Any]] = None
    if check_metrics_api:
        m_mod = loaded_mods.get("src.cranovision.training.metrics_v2") or importlib.import_module(
            "src.cranovision.training.metrics_v2"
        )
        l_mod = None
        if check_losses_api:
            l_mod = loaded_mods.get("src.cranovision.training.losses_v2") or importlib.import_module(
                "src.cranovision.training.losses_v2"
            )
        metrics_check = verify_metrics_module_api_v2(
            m_mod, l_mod, expected_hd95_penalty_mm=expected_hd95_penalty_mm
        )

    return {
        "runtime_checks_version": RUNTIME_CHECKS_V2_VERSION,
        "sys_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "repo_root": str(root),
        "code_provenance": prov,
        "imported_module_paths": imported_paths,
        "metrics_api_check": metrics_check,
        "kernel_verified": True,
    }
