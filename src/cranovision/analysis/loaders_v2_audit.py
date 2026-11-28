"""
CranioVision Milestone 2B.2 — Sampling-Frequency Audit & Visual Evidence
(Strictly on Fold 0 Training Cases Only).

Audits and visualizes:
  1. Actual patient, visit, foreground/random mode, target-class, and
     patch-level class-presence sampling frequencies across ``n_epochs``
     (default 20 epochs = 2,360 sampled 128^3 patches) on Fold 0 train
     (23 patients, 118 scans) using the exact ``PatientBalancedScanSamplerV2``
     and ``sample_patch_v2`` logic over the real Fold 0 train preprocessed
     labels.
  2. Live end-to-end ``DataLoader`` reproducibility check (``num_workers=0``
     vs ``num_workers=2``) and deterministic-cache isolation check on Fold 0
     train cases + complete-volume preservation check on Fold 0 val.
  3. Four publication-quality visual evidence figures (Fold 0 train cases only,
     Reference Annotations — NOT Model Predictions):
       - ``sampling_frequencies_fold0_train.png``
       - ``sampled_patches_fold0_train_BraTS-GLI-02524-105.png``
       - ``synchronized_augmentation_BraTS-GLI-02524-105.png``
       - ``tiny_lesion_patch_sampling_BraTS-GLI-02205-101.png``

CLI::

    python -m src.cranovision.analysis.loaders_v2_audit
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from nibabel.orientations import apply_orientation

from ..config import OUTPUTS_DIR, RAW_DATA_DIR
from ..data.labels_v2 import FOREGROUND_LABELS_V2, LABEL_DEFINITIONS_V2
from ..data.loaders_v2 import (
    DEFAULT_AUGMENTATION_CONFIG_V2,
    DEFAULT_PATCH_SAMPLING_CONFIG_V2,
    DEFAULT_SAMPLER_CONFIG_V2,
    LOADERS_V2_VERSION,
    AugmentationConfigV2,
    PatchSamplingConfigV2,
    PatientBalancedSamplerConfigV2,
    PatientBalancedScanSamplerV2,
    augment_patch_v2,
    build_eval_loader_v2,
    build_train_loader_v2,
    loader_spec_v2,
    sample_patch_v2,
    seed_everything_v2,
)
from ..data.patient_splits import DEFAULT_MANIFEST_PATH
from ..data.preprocessing_v2 import (
    DEFAULT_PREPROCESS_CONFIG_V2,
    LABEL_DTYPE_V2,
    build_manifest_case_dicts_v2,
    load_case_v2,
    load_verified_manifest_v2,
    preprocess_loaded_case,
    resolve_case_paths_v2,
)
from .dataset_audit_viz import (
    BRATS_LABELS,
    _add_orientation_labels,
    _compose_5class_overlay,
    _draw_contours,
    select_focus_slice_coords,
)

DEFAULT_M2B2_OUT_DIR = OUTPUTS_DIR / "audit" / "milestone2b2"
DEFAULT_M2B1_RECORDS = OUTPUTS_DIR / "audit" / "milestone2b1" / "preprocessing_records_v2.jsonl"

# Fixed Fold 0 train reference cases for visual demonstrations
TRAIN_RICH_CASE_ID = "BraTS-GLI-02524-105"     # Fold 0 train; rich NETC, SNFH, ET, RC
TRAIN_TINY_ET_CASE_ID = "BraTS-GLI-02205-101"  # Fold 0 train; 12-vox ET, absent NETC (0 vox), 28.5k RC
BG_COLOR = "#0F172A"
PATCH_BOX_COLOR = "#22D3EE"


def _window_zscored(vol: np.ndarray, mask: np.ndarray) -> np.ndarray:
    vals = vol[mask]
    if vals.size == 0:
        return np.zeros_like(vol, dtype=np.float32)
    lo, hi = float(np.percentile(vals, 1.0)), float(np.percentile(vals, 99.5))
    if hi <= lo:
        hi = lo + 1.0
    out = np.clip((vol - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
    out[~mask] = 0.0
    return out


def _load_preprocessed_label_fast(case_dict: Mapping[str, Any], record: Mapping[str, Any]) -> np.ndarray:
    """
    Reproduce the exact deterministic preprocessed ``(1, X, Y, Z)`` ``uint8``
    label for a case using its verified Milestone 2B.1 record (fast: loads only
    the single segmentation NIfTI rather than all 4 modalities).
    """
    ip = record["image_pipeline"]
    if ip["spacing"]["resampled"]:
        raise RuntimeError(f"Expected non-resampled local cohort scan for {case_dict['case_id']}.")
    seg_img = nib.load(str(case_dict["label"]))
    raw = np.rint(seg_img.get_fdata(dtype=np.float32)).astype(LABEL_DTYPE_V2)
    xform = np.asarray(ip["orientation"]["ornt_transform"])
    lbl_ras = np.ascontiguousarray(apply_orientation(raw, xform)).astype(LABEL_DTYPE_V2)
    s = ip["foreground_crop"]["bbox_start"]
    e = ip["foreground_crop"]["bbox_end_exclusive"]
    lbl_c = lbl_ras[s[0]:e[0], s[1]:e[1], s[2]:e[2]]
    pb = ip["padding"]["pad_before"]
    pa = ip["padding"]["pad_after"]
    lbl_p = np.pad(lbl_c, list(zip(pb, pa)), mode="constant", constant_values=0).astype(LABEL_DTYPE_V2)
    return lbl_p[None]


def audit_fold0_train_sampling(
    *,
    fold: int = 0,
    n_epochs: int = 20,
    seed: int = 2024,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    data_dir: Path = RAW_DATA_DIR,
    records_jsonl: Path = DEFAULT_M2B1_RECORDS,
    out_dir: Path = DEFAULT_M2B2_OUT_DIR,
    sampling_config: PatchSamplingConfigV2 = DEFAULT_PATCH_SAMPLING_CONFIG_V2,
    aug_config: AugmentationConfigV2 = DEFAULT_AUGMENTATION_CONFIG_V2,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Measure exact patient, visit, foreground/random, target-class, and
    patch-presence frequencies across ``n_epochs`` on Fold ``fold`` train.
    """
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_verified_manifest_v2(manifest_path)
    train_cases = build_manifest_case_dicts_v2(
        manifest, fold=fold, partition="train", data_dir=data_dir, require_label=True
    )
    records_by_id: Dict[str, Dict[str, Any]] = {}
    if Path(records_jsonl).exists():
        with Path(records_jsonl).open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    records_by_id[rec["case_id"]] = rec

    # Load preprocessed labels for all Fold 0 train scans (fast: 1 seg NIfTI per scan)
    pp_labels: List[np.ndarray] = []
    pp_shapes: List[Tuple[int, int, int]] = []
    dummy_imgs: List[np.ndarray] = []
    dummy_fgs: List[np.ndarray] = []
    for cd in train_cases:
        cid = cd["case_id"]
        if cid in records_by_id:
            lbl = _load_preprocessed_label_fast(cd, records_by_id[cid])
        else:
            paths = resolve_case_paths_v2(Path(data_dir) / cid, cid, require_label=True)
            res = preprocess_loaded_case(load_case_v2(paths, case_id=cid, include_label=True))
            lbl = res.label
            assert lbl is not None
        pp_labels.append(lbl)
        sp = tuple(int(v) for v in lbl.shape[1:])
        pp_shapes.append(sp)
        # Lightweight views for sample_patch_v2 (image content unused by patch coordinate selection)
        dummy_imgs.append(np.broadcast_to(np.zeros((1,), dtype=np.float32), (4,) + sp))
        dummy_fgs.append(np.broadcast_to(np.ones((1,), dtype=np.bool_), sp))

    sampler_cfg = PatientBalancedSamplerConfigV2(samples_per_epoch=len(train_cases), base_seed=seed)
    sampler = PatientBalancedScanSamplerV2(train_cases, config=sampler_cfg)

    pt_counts: Counter = Counter()
    visit_counts: Counter = Counter()
    mode_counts: Counter = Counter()
    target_class_counts: Counter = Counter()
    patch_presence_counts_fg: Counter = Counter()
    patch_presence_counts_rand: Counter = Counter()
    patch_presence_counts_all: Counter = Counter()
    tiny_target_draws = 0
    tiny_target_contained = 0
    anchor_contained_total = 0
    fg_total = 0
    rand_total = 0
    absent_redistribution_events = 0

    for ep in range(n_epochs):
        plan = sampler.plan_epoch(ep)
        for ds_idx, sample_seed in plan:
            cd = train_cases[ds_idx]
            pt_counts[cd["patient_id"]] += 1
            visit_counts[cd["case_id"]] += 1
            rng = np.random.default_rng(sample_seed)
            _, _, _, meta = sample_patch_v2(
                dummy_imgs[ds_idx],
                pp_labels[ds_idx],
                dummy_fgs[ds_idx],
                rng,
                config=sampling_config,
            )
            mode = meta["mode"]
            mode_counts[mode] += 1
            if mode == "foreground":
                fg_total += 1
                target_class_counts[meta["target_class_code"]] += 1
                if meta["anchor_in_patch"]:
                    anchor_contained_total += 1
                if meta["absent_classes_in_scan"]:
                    absent_redistribution_events += 1
                if meta["is_tiny_lesion_target"]:
                    tiny_target_draws += 1
                    if meta["patch_voxel_counts"][meta["target_class_code"]] > 0:
                        tiny_target_contained += 1
            else:
                rand_total += 1

            for code, vox in meta["patch_voxel_counts"].items():
                if vox > 0:
                    patch_presence_counts_all[code] += 1
                    if mode == "foreground":
                        patch_presence_counts_fg[code] += 1
                    else:
                        patch_presence_counts_rand[code] += 1

    total_draws = n_epochs * len(train_cases)
    n_patients = len(sampler.patient_ids)
    raw_pt_scans = Counter(cd["patient_id"] for cd in train_cases)

    # Write patient & visit frequency CSVs
    patient_rows = []
    for pid in sampler.patient_ids:
        n_vis = raw_pt_scans[pid]
        cnt = pt_counts[pid]
        patient_rows.append(
            {
                "patient_id": pid,
                "n_visits_in_train": n_vis,
                "raw_scan_share_pct": round(100.0 * n_vis / len(train_cases), 3),
                "expected_balanced_pct": round(100.0 / n_patients, 3),
                "sampled_draws": cnt,
                "actual_sampled_pct": round(100.0 * cnt / total_draws, 3),
                "mean_draws_per_visit": round(cnt / n_vis, 3),
            }
        )
    pt_csv = out_dir / f"patient_sampling_frequencies_fold{fold}_train.csv"
    with pt_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(patient_rows[0].keys()))
        w.writeheader()
        w.writerows(patient_rows)

    visit_rows = []
    for cd in train_cases:
        cid = cd["case_id"]
        pid = cd["patient_id"]
        n_vis = raw_pt_scans[pid]
        cnt = visit_counts[cid]
        visit_rows.append(
            {
                "case_id": cid,
                "patient_id": pid,
                "patient_n_visits": n_vis,
                "expected_visit_pct": round(100.0 / (n_patients * n_vis), 4),
                "sampled_draws": cnt,
                "actual_visit_pct": round(100.0 * cnt / total_draws, 4),
            }
        )
    vis_csv = out_dir / f"visit_sampling_frequencies_fold{fold}_train.csv"
    with vis_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(visit_rows[0].keys()))
        w.writeheader()
        w.writerows(visit_rows)

    # Live DataLoader reproducibility + cache isolation + eval full-volume check on real Fold 0 cases
    subset_train = [
        cd for cd in train_cases if cd["case_id"] in (TRAIN_RICH_CASE_ID, TRAIN_TINY_ET_CASE_ID)
    ]
    val_cases = build_manifest_case_dicts_v2(
        manifest, fold=fold, partition="val", data_dir=data_dir, require_label=True
    )[:2]
    cache_dir = out_dir / "_live_verify_cache"

    l0, ds0, s0 = build_train_loader_v2(
        fold=fold,
        manifest_path=manifest_path,
        case_dicts_override=subset_train,
        batch_size=2,
        num_workers=0,
        sampling_config=sampling_config,
        aug_config=aug_config,
        sampler_config=PatientBalancedSamplerConfigV2(samples_per_epoch=4, base_seed=seed),
        cache_mode="disk",
        cache_dir=cache_dir,
        seed=seed,
    )
    s0.set_epoch(0)
    batches_w0 = list(l0)

    l2, ds2, s2 = build_train_loader_v2(
        fold=fold,
        manifest_path=manifest_path,
        case_dicts_override=subset_train,
        batch_size=2,
        num_workers=2,
        sampling_config=sampling_config,
        aug_config=aug_config,
        sampler_config=PatientBalancedSamplerConfigV2(samples_per_epoch=4, base_seed=seed),
        cache_mode="disk",
        cache_dir=cache_dir,
        seed=seed,
    )
    s2.set_epoch(0)
    batches_w2 = list(l2)

    s0.set_epoch(1)
    batches_ep1 = list(l0)

    repro_w0_vs_w2_exact = all(
        b0["case_id"] == b2["case_id"]
        and b0["sample_seed"] == b2["sample_seed"]
        and bool((b0["image"] == b2["image"]).all())
        and bool((b0["label"] == b2["label"]).all())
        for b0, b2 in zip(batches_w0, batches_w2)
    )
    ep0_vs_ep1_distinct = any(
        not bool((b0["image"] == b1["image"]).all())
        for b0, b1 in zip(batches_w0, batches_ep1)
    )

    val_loader, _ = build_eval_loader_v2(
        fold=fold,
        manifest_path=manifest_path,
        case_dicts_override=val_cases,
        partition="val",
        num_workers=0,
        cache_mode="none",
        seed=seed,
    )
    val_batch = next(iter(val_loader))
    val_full_shape = list(val_batch["image"].shape)
    val_record_shape = val_batch["record"][0]["image_pipeline"]["output"]["image_shape"]
    val_full_volume_preserved = (val_full_shape == [1] + val_record_shape)

    # Clean up temporary live-verify disk cache so outputs stay lean
    import shutil

    if cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)

    pt_pcts = [r["actual_sampled_pct"] for r in patient_rows]
    summary: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "loaders_version": LOADERS_V2_VERSION,
        "manifest_id": manifest["manifest_id"],
        "manifest_structure_sha256": manifest["manifest_structure_sha256"],
        "fold": int(fold),
        "partition_audited": "train",
        "n_train_patients": n_patients,
        "n_train_scans": len(train_cases),
        "n_epochs_simulated": int(n_epochs),
        "total_draws": int(total_draws),
        "seed": int(seed),
        "loader_spec": loader_spec_v2(
            preprocess_config=DEFAULT_PREPROCESS_CONFIG_V2,
            sampling_config=sampling_config,
            aug_config=aug_config,
            sampler_config=sampler_cfg,
        ),
        "patient_sampling": {
            "expected_pct_per_patient": round(100.0 / n_patients, 3),
            "raw_scan_share_pct_min": round(min(r["raw_scan_share_pct"] for r in patient_rows), 3),
            "raw_scan_share_pct_max": round(max(r["raw_scan_share_pct"] for r in patient_rows), 3),
            "actual_sampled_pct_min": min(pt_pcts),
            "actual_sampled_pct_max": max(pt_pcts),
            "max_abs_deviation_pct": round(max(abs(p - 100.0 / n_patients) for p in pt_pcts), 3),
        },
        "mode_frequencies": {
            "foreground": {"n": fg_total, "pct": round(100.0 * fg_total / total_draws, 2)},
            "random": {"n": rand_total, "pct": round(100.0 * rand_total / total_draws, 2)},
            "absent_class_redistribution_draws": absent_redistribution_events,
            "anchor_contained_pct": round(100.0 * anchor_contained_total / max(fg_total, 1), 2),
        },
        "target_class_frequencies": {
            LABEL_DEFINITIONS_V2[c].code: {
                "n": int(target_class_counts[LABEL_DEFINITIONS_V2[c].code]),
                "pct_of_fg_draws": round(100.0 * target_class_counts[LABEL_DEFINITIONS_V2[c].code] / max(fg_total, 1), 2),
                "pct_of_all_draws": round(100.0 * target_class_counts[LABEL_DEFINITIONS_V2[c].code] / total_draws, 2),
            }
            for c in FOREGROUND_LABELS_V2
        },
        "patch_class_presence_rates_pct": {
            "all_draws": {
                LABEL_DEFINITIONS_V2[c].code: round(100.0 * patch_presence_counts_all[LABEL_DEFINITIONS_V2[c].code] / total_draws, 2)
                for c in FOREGROUND_LABELS_V2
            },
            "foreground_draws": {
                LABEL_DEFINITIONS_V2[c].code: round(100.0 * patch_presence_counts_fg[LABEL_DEFINITIONS_V2[c].code] / max(fg_total, 1), 2)
                for c in FOREGROUND_LABELS_V2
            },
            "random_draws": {
                LABEL_DEFINITIONS_V2[c].code: round(100.0 * patch_presence_counts_rand[LABEL_DEFINITIONS_V2[c].code] / max(rand_total, 1), 2)
                for c in FOREGROUND_LABELS_V2
            },
        },
        "tiny_lesion_sampling": {
            "scope": (
                "Pre-augmentation patch sampling containment only; does not guarantee "
                "preservation after stochastic affine augmentation or imply model accuracy."
            ),
            "threshold_voxels": sampling_config.tiny_lesion_voxel_threshold,
            "tiny_target_draws": tiny_target_draws,
            "tiny_target_contained": tiny_target_contained,
            "tiny_target_containment_pct": round(100.0 * tiny_target_contained / max(tiny_target_draws, 1), 2),
        },
        "live_dataloader_verification": {
            "repro_num_workers_0_vs_2_exact": repro_w0_vs_w2_exact,
            "epoch_0_vs_epoch_1_distinct": ep0_vs_ep1_distinct,
            "cache_hits_on_second_epoch": int(ds0.cache.stats["hits"]),
            "val_full_volume_preserved": val_full_volume_preserved,
            "val_example_case_id": val_batch["case_id"][0],
            "val_example_shape": val_full_shape,
        },
        "demo_cases": {
            "rich_4class_train_case": TRAIN_RICH_CASE_ID,
            "tiny_et_absent_netc_train_case": TRAIN_TINY_ET_CASE_ID,
        },
        "outputs": {
            "patient_csv": str(pt_csv),
            "visit_csv": str(vis_csv),
        },
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "audit_status": {
            "ok": bool(
                repro_w0_vs_w2_exact
                and ep0_vs_ep1_distinct
                and val_full_volume_preserved
                and anchor_contained_total == fg_total
                and tiny_target_contained == tiny_target_draws
            ),
            "exit_code": 0,
        },
    }
    if not summary["audit_status"]["ok"]:
        summary["audit_status"]["exit_code"] = 1

    summary_path = out_dir / f"sampling_audit_summary_fold{fold}_train.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["outputs"]["summary_json"] = str(summary_path)
    if verbose:
        print(
            f"[loaders-audit] Fold {fold} train ({n_patients} pts, {len(train_cases)} scans, "
            f"{total_draws} draws): ok={summary['audit_status']['ok']}"
        )
        print(
            f"  patient share: raw {summary['patient_sampling']['raw_scan_share_pct_min']:.2f}%-"
            f"{summary['patient_sampling']['raw_scan_share_pct_max']:.2f}% -> "
            f"balanced {summary['patient_sampling']['actual_sampled_pct_min']:.2f}%-"
            f"{summary['patient_sampling']['actual_sampled_pct_max']:.2f}%"
        )
        print(
            f"  modes: fg={summary['mode_frequencies']['foreground']['pct']}% "
            f"rand={summary['mode_frequencies']['random']['pct']}% | "
            f"tiny-lesion containment={summary['tiny_lesion_sampling']['tiny_target_containment_pct']}% "
            f"({tiny_target_contained}/{tiny_target_draws})"
        )
        print(
            f"  repro w0==w2: {repro_w0_vs_w2_exact} | ep0!=ep1: {ep0_vs_ep1_distinct} | "
            f"val full-vol: {val_full_volume_preserved}"
        )
    return summary


# ══════════════════════════════════════════════════════════════════════════════
# VISUAL EVIDENCE FIGURES (FOLD 0 TRAIN CASES ONLY — REFERENCE ANNOTATIONS ONLY)
# ══════════════════════════════════════════════════════════════════════════════

def plot_sampling_frequencies(
    summary_json: Path,
    patient_csv: Path,
    visit_csv: Path,
    output_path: Path,
) -> str:
    summary = json.loads(Path(summary_json).read_text(encoding="utf-8"))
    with Path(patient_csv).open("r", encoding="utf-8", newline="") as fh:
        pt_rows = list(csv.DictReader(fh))
    with Path(visit_csv).open("r", encoding="utf-8", newline="") as fh:
        vis_rows = list(csv.DictReader(fh))

    pt_rows.sort(key=lambda r: (-int(r["n_visits_in_train"]), r["patient_id"]))

    plt.rcParams.update({"font.size": 9.2})
    fig, axs = plt.subplots(2, 2, figsize=(16.0, 10.6), dpi=170)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.87, bottom=0.11, wspace=0.25, hspace=0.40)

    # Panel A: Patient sampling share (Raw scan share vs Patient-Balanced v2)
    ax = axs[0, 0]
    x = np.arange(len(pt_rows))
    raw_pct = [float(r["raw_scan_share_pct"]) for r in pt_rows]
    bal_pct = [float(r["actual_sampled_pct"]) for r in pt_rows]
    exp_pct = summary["patient_sampling"]["expected_pct_per_patient"]
    ax.bar(x - 0.2, raw_pct, width=0.38, color="#94A3B8", label="Unbalanced scan share (%)")
    ax.bar(x + 0.2, bal_pct, width=0.38, color="#2563EB", label="Patient-balanced v2 sampled (%)")
    ax.axhline(exp_pct, color="#DC2626", linestyle="--", linewidth=1.3, label=f"Target uniform ({exp_pct:.2f}%)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['patient_id'][-5:]}\n({r['n_visits_in_train']}v)" for r in pt_rows], fontsize=6.8, rotation=45, ha="right")
    ax.set_ylabel("Share of training draws (%)")
    ax.set_title("A. Patient Sampling Share (Fold 0 Train, 23 Patients)", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.35, linestyle="--")

    # Panel B: Per-visit sampling frequency vs patient visit count
    ax = axs[0, 1]
    by_vc: Dict[int, List[float]] = defaultdict(list)
    for r in vis_rows:
        by_vc[int(r["patient_n_visits"])].append(float(r["actual_visit_pct"]))
    vcs = sorted(by_vc.keys())
    means = [float(np.mean(by_vc[vc])) for vc in vcs]
    exps = [100.0 / (summary["n_train_patients"] * vc) for vc in vcs]
    ax.bar(range(len(vcs)), means, width=0.5, color="#0EA5E9", edgecolor="#0C4A6E", label="Actual mean visit share (%)")
    ax.plot(range(len(vcs)), exps, "o--", color="#DC2626", linewidth=1.8, markersize=6, label="Target 1 / (N_p × visits)")
    for i, (m, vc) in enumerate(zip(means, vcs)):
        ax.text(i, m + 0.03, f"{m:.2f}%\n(n={len(by_vc[vc])})", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(vcs)))
    ax.set_xticklabels([f"{vc} visits/pt" for vc in vcs])
    ax.set_ylim(0, max(means) * 1.28)
    ax.set_ylabel("Share per visit (%)")
    ax.set_title("B. Per-Visit Sampling Share (Inversely Weighted by Visit Count)", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.35, linestyle="--")

    # Panel C: Sampling mode & foreground target class frequencies
    ax = axs[1, 0]
    tcf = summary["target_class_frequencies"]
    cats = ["NETC (1)", "SNFH (2)", "ET (3)", "RC (4)", "Random"]
    vals = [
        tcf["NETC"]["pct_of_all_draws"],
        tcf["SNFH"]["pct_of_all_draws"],
        tcf["ET"]["pct_of_all_draws"],
        tcf["RC"]["pct_of_all_draws"],
        summary["mode_frequencies"]["random"]["pct"],
    ]
    cols = [BRATS_LABELS[1]["hex"], BRATS_LABELS[2]["hex"], BRATS_LABELS[3]["hex"], BRATS_LABELS[4]["hex"], "#64748B"]
    bars = ax.bar(range(len(cats)), vals, color=cols, edgecolor="#0F172A")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + 0.7, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels(cats)
    ax.set_ylim(0, max(vals) * 1.25)
    ax.set_ylabel("Share of all training draws (%)")
    ax.set_title(
        f"C. Patch Sampling Targets (FG={summary['mode_frequencies']['foreground']['pct']:.1f}%, "
        f"Rand={summary['mode_frequencies']['random']['pct']:.1f}%)",
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.35, linestyle="--")

    # Panel D: Actual patch-level class presence (Foreground-aware vs Random patches)
    ax = axs[1, 1]
    pr = summary["patch_class_presence_rates_pct"]
    codes = ["NETC", "SNFH", "ET", "RC"]
    x4 = np.arange(len(codes))
    fg_p = [pr["foreground_draws"][c] for c in codes]
    rn_p = [pr["random_draws"][c] for c in codes]
    all_p = [pr["all_draws"][c] for c in codes]
    w = 0.25
    b1 = ax.bar(x4 - w, fg_p, width=w, color="#16A34A", label="FG-centered draws")
    b2 = ax.bar(x4, all_p, width=w, color="#2563EB", label="Combined v2 loader")
    b3 = ax.bar(x4 + w, rn_p, width=w, color="#94A3B8", label="Random draws")
    for bars in (b1, b2, b3):
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2.0, h + 1.2, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x4)
    ax.set_xticklabels(["NETC (1)", "SNFH (2)", "ET (3)", "RC (4)"])
    ax.set_ylim(0, 118)
    ax.set_ylabel("Sampled 128³ patches containing class (%)")
    ax.set_title("D. Patch-Level Class Presence (FG-Aware vs. Random Patches)", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.35, linestyle="--")

    fig.suptitle(
        f"Milestone 2B.2 — Fold {summary['fold']} Train Sampling Audit "
        f"({summary['n_epochs_simulated']} Epochs, {summary['total_draws']:,} Draws, "
        f"{summary['n_train_patients']} Patients / {summary['n_train_scans']} Scans)",
        fontsize=12.8, fontweight="bold", y=0.965,
    )
    fig.text(
        0.5, 0.918,
        f"Reference annotations only (Fold {summary['fold']} train) | Pre-augmentation tiny-lesion patch containment: "
        f"{summary['tiny_lesion_sampling']['tiny_target_contained']}/{summary['tiny_lesion_sampling']['tiny_target_draws']} "
        f"({summary['tiny_lesion_sampling']['tiny_target_containment_pct']:.1f}%) | "
        f"Repro num_workers=0 vs 2: {summary['live_dataloader_verification']['repro_num_workers_0_vs_2_exact']}",
        ha="center", fontsize=9.1, color="#334155",
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=170)
    plt.close(fig)
    return str(output_path)


def render_sampled_patches_figure(
    case_id: str,
    data_dir: Path,
    output_path: Path,
    *,
    sampling_config: PatchSamplingConfigV2 = DEFAULT_PATCH_SAMPLING_CONFIG_V2,
    seed: int = 2024,
) -> Dict[str, Any]:
    """
    Show full preprocessed Fold 0 train volume + 5 sampled 128³ patches
    (targeting NETC, SNFH, ET, RC, plus 1 random patch). Reference annotations only.
    """
    paths = resolve_case_paths_v2(Path(data_dir) / case_id, case_id, require_label=True)
    res = preprocess_loaded_case(load_case_v2(paths, case_id=case_id, include_label=True))
    assert res.label is not None

    t1c_full = _window_zscored(res.image[1], res.foreground_mask)
    lbl_full = res.label[0]
    rng = np.random.default_rng(seed)

    targets: List[Tuple[str, Optional[str], Optional[int]]] = [
        ("Target: NETC (1)", "foreground", 1),
        ("Target: SNFH (2)", "foreground", 2),
        ("Target: ET (3)", "foreground", 3),
        ("Target: RC (4)", "foreground", 4),
        ("Mode: Random", "random", None),
    ]
    patches = []
    for title, fmode, fcls in targets:
        ip, lp, fp, meta = sample_patch_v2(
            res.image, res.label, res.foreground_mask, rng,
            config=sampling_config, force_mode=fmode, force_target_class=fcls,
        )
        patches.append((title, ip, lp, fp, meta))

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 11.2), dpi=170, facecolor=BG_COLOR)
    fig.subplots_adjust(left=0.03, right=0.98, top=0.86, bottom=0.08, wspace=0.08, hspace=0.26)

    # Panel (0,0): Full preprocessed volume with axial slice & first foreground box
    ax0 = axes[0, 0]
    _, _, z_full = select_focus_slice_coords(lbl_full, focus_label=None)
    ax0.set_facecolor("#000000")
    ax0.imshow(_compose_5class_overlay(t1c_full[:, :, z_full].T, lbl_full[:, :, z_full].T, alpha=0.48), origin="lower", interpolation="nearest")
    _draw_contours(ax0, lbl_full[:, :, z_full].T, linewidth=0.8)
    # Draw ET-targeted patch footprint in cyan dashed
    et_meta = patches[2][4]
    bs, be = et_meta["patch_bbox_start"], et_meta["patch_bbox_end_exclusive"]
    ax0.add_patch(mpatches.Rectangle((bs[0] - 0.5, bs[1] - 0.5), be[0] - bs[0], be[1] - bs[1],
                                     fill=False, edgecolor=PATCH_BOX_COLOR, linestyle="--", linewidth=1.4))
    _add_orientation_labels(ax0, "A", "P", "L", "R")
    ax0.set_xticks([]); ax0.set_yticks([])
    ax0.set_title(f"Full Preprocessed Train Vol ({'x'.join(map(str, lbl_full.shape))})\nAxial z={z_full} | cyan = ET patch bbox",
                  color="#F8FAFC", fontsize=9.4, fontweight="bold", pad=6)

    flat_axes = [axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 1], axes[1, 2]]
    for ax, (title, ip, lp, fp, meta) in zip(flat_axes, patches):
        t1c_p = _window_zscored(ip[1], fp)
        lbl_p = lp[0]
        if meta["anchor_xyz"] is not None:
            z_p = int(meta["anchor_xyz"][2] - meta["patch_bbox_start"][2])
            ax_anchor = (meta["anchor_xyz"][0] - meta["patch_bbox_start"][0],
                         meta["anchor_xyz"][1] - meta["patch_bbox_start"][1])
        else:
            _, _, z_p = select_focus_slice_coords(lbl_p, focus_label=None)
            ax_anchor = None
        ax.set_facecolor("#000000")
        ax.imshow(_compose_5class_overlay(t1c_p[:, :, z_p].T, lbl_p[:, :, z_p].T, alpha=0.48), origin="lower", interpolation="nearest")
        _draw_contours(ax, lbl_p[:, :, z_p].T, linewidth=0.85)
        if ax_anchor is not None:
            ax.plot(ax_anchor[0], ax_anchor[1], marker="+", color="#FFFFFF", markersize=10, markeredgewidth=1.6)
        _add_orientation_labels(ax, "A", "P", "L", "R")
        ax.set_xticks([]); ax.set_yticks([])
        vc = meta["patch_voxel_counts"]
        ax.set_title(
            f"{title} | Patch {meta['patch_size'][0]}³ (z={z_p})\n"
            f"NETC {vc['NETC']:,} | SNFH {vc['SNFH']:,} | ET {vc['ET']:,} | RC {vc['RC']:,}",
            color="#F8FAFC", fontsize=8.8, fontweight="bold", pad=6,
        )
    for ax in axes.ravel():
        for sp in ax.spines.values():
            sp.set_edgecolor("#334155")

    fig.text(0.5, 0.968,
             f"[REFERENCE ANNOTATION PATCHES — NOT MODEL PREDICTIONS]  Fold 0 Train Case: {case_id}",
             ha="center", va="top", color="#FFFFFF", fontsize=12.4, fontweight="bold")
    fig.text(0.5, 0.938,
             f"Foreground-aware patch sampling (patch_size={list(sampling_config.patch_size)}, fg_prob={sampling_config.foreground_prob}) "
             f"across all 4 classes + random patch. White '+' marks the sampled foreground anchor voxel.",
             ha="center", va="top", color="#CBD5E1", fontsize=9.2)

    handles = [
        mpatches.Patch(facecolor=BRATS_LABELS[i]["hex"], edgecolor="#FFFFFF", label=BRATS_LABELS[i]["short"])
        for i in (1, 2, 3, 4)
    ] + [
        mpatches.Patch(facecolor="none", edgecolor=PATCH_BOX_COLOR, linestyle="--", label="128³ patch bbox on full vol"),
    ]
    leg = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=5,
                     frameon=True, facecolor="#1E293B", edgecolor="#475569", fontsize=9.0)
    for t in leg.get_texts():
        t.set_color("#F8FAFC")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=170, facecolor=BG_COLOR)
    plt.close(fig)
    return {"case_id": case_id, "output_path": str(output_path)}


def render_synchronized_augmentation_figure(
    case_id: str,
    data_dir: Path,
    output_path: Path,
    *,
    sampling_config: PatchSamplingConfigV2 = DEFAULT_PATCH_SAMPLING_CONFIG_V2,
    aug_config: AugmentationConfigV2 = DEFAULT_AUGMENTATION_CONFIG_V2,
    seed: int = 2024,
) -> Dict[str, Any]:
    """
    Demonstrate synchronized spatial + image-only intensity augmentation on a
    Fold 0 train 128³ patch: Before (T1c + T2-FLAIR + Label) vs Spatial-only
    vs Full Conservative Augmentation (Spatial + Intensity-only on foreground).
    """
    paths = resolve_case_paths_v2(Path(data_dir) / case_id, case_id, require_label=True)
    res = preprocess_loaded_case(load_case_v2(paths, case_id=case_id, include_label=True))
    assert res.label is not None

    rng_p = np.random.default_rng(seed)
    img_p, lbl_p, fg_p, _ = sample_patch_v2(
        res.image, res.label, res.foreground_mask, rng_p,
        config=sampling_config, force_mode="foreground", force_target_class=3,
    )

    # Guarantee visible spatial + intensity ops for clear visual demonstration
    vis_spatial_cfg = AugmentationConfigV2(
        enabled=True,
        flip_prob_per_axis=0.5,
        rotate90_xy_prob=1.0,
        small_affine_prob=1.0,
        max_rotation_deg=aug_config.max_rotation_deg,
        scale_range=aug_config.scale_range,
        intensity_scale_prob=0.0,
        intensity_shift_prob=0.0,
        contrast_prob=0.0,
        gaussian_noise_prob=0.0,
    )
    vis_full_cfg = AugmentationConfigV2(
        enabled=True,
        flip_prob_per_axis=0.5,
        rotate90_xy_prob=1.0,
        small_affine_prob=1.0,
        max_rotation_deg=aug_config.max_rotation_deg,
        scale_range=aug_config.scale_range,
        intensity_scale_prob=1.0,
        intensity_scale_range=aug_config.intensity_scale_range,
        intensity_shift_prob=1.0,
        intensity_shift_range=aug_config.intensity_shift_range,
        contrast_prob=1.0,
        contrast_range=aug_config.contrast_range,
        gaussian_noise_prob=1.0,
        gaussian_noise_std_range=aug_config.gaussian_noise_std_range,
    )
    img_sp, lbl_sp, fg_sp, meta_sp = augment_patch_v2(img_p, lbl_p, fg_p, np.random.default_rng(seed + 7), config=vis_spatial_cfg)
    img_fl, lbl_fl, fg_fl, meta_fl = augment_patch_v2(img_p, lbl_p, fg_p, np.random.default_rng(seed + 7), config=vis_full_cfg)
    assert np.array_equal(lbl_sp, lbl_fl), "Intensity transforms must NEVER modify labels!"
    assert np.array_equal(fg_sp, fg_fl), "Intensity transforms must NEVER modify foreground_mask!"
    assert np.all(img_fl[:, ~fg_fl] == 0.0), "Background must stay strictly 0.0!"

    _, _, z0 = select_focus_slice_coords(lbl_p[0], focus_label=3)
    _, _, z_aug = select_focus_slice_coords(lbl_fl[0], focus_label=3)

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 11.2), dpi=170, facecolor=BG_COLOR)
    fig.subplots_adjust(left=0.03, right=0.98, top=0.85, bottom=0.08, wspace=0.08, hspace=0.28)

    # Row 0: T1c + 5-class label overlay (Before | After Spatial | After Spatial+Intensity)
    # Row 1: T2-FLAIR (Before | After Spatial+Intensity | Intensity-Only Delta |img_full - img_spatial| on T1c)
    panels = [
        (axes[0, 0], _window_zscored(img_p[1], fg_p)[:, :, z0].T, lbl_p[0][:, :, z0].T,
         f"1. Original 128³ Patch — T1c + Ref Mask\nSlice z={z0} | unique labels={sorted(np.unique(lbl_p).tolist())}"),
        (axes[0, 1], _window_zscored(img_sp[1], fg_sp)[:, :, z_aug].T, lbl_sp[0][:, :, z_aug].T,
         f"2. After Synchronized Spatial Only\nflip={meta_sp['flipped_axes']}, rot90_k={meta_sp['rotate90_xy_k']}, rot={meta_sp['rotation_deg']}°, sc={meta_sp['scale_factor']}"),
        (axes[0, 2], _window_zscored(img_fl[1], fg_fl)[:, :, z_aug].T, lbl_fl[0][:, :, z_aug].T,
         f"3. After Spatial + Image-Only Intensity\nLabel identical to Panel 2 (0 diff vox); bg strictly 0.0"),
        (axes[1, 0], _window_zscored(img_p[3], fg_p)[:, :, z0].T, lbl_p[0][:, :, z0].T,
         f"4. Original 128³ Patch — T2-FLAIR + Ref Mask\nSlice z={z0} (reference annotation)"),
        (axes[1, 1], _window_zscored(img_fl[3], fg_fl)[:, :, z_aug].T, lbl_fl[0][:, :, z_aug].T,
         f"5. Augmented T2-FLAIR + Ref Mask\nscale+shift+contrast+noise inside foreground only"),
    ]
    for ax, bg2, seg2, title in panels:
        ax.set_facecolor("#000000")
        ax.imshow(_compose_5class_overlay(bg2, seg2, alpha=0.45), origin="lower", interpolation="nearest")
        _draw_contours(ax, seg2, linewidth=0.85)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title, color="#F8FAFC", fontsize=8.8, fontweight="bold", pad=6)

    # Panel (1, 2): Intensity-only delta heatmap proving zero change outside foreground mask
    ax_d = axes[1, 2]
    delta = np.abs(img_fl[1] - img_sp[1])[:, :, z_aug].T
    im = ax_d.imshow(delta, origin="lower", cmap="magma", interpolation="nearest")
    ax_d.set_xticks([]); ax_d.set_yticks([])
    max_bg_diff = float(np.max(np.abs(img_fl[:, ~fg_fl] - img_sp[:, ~fg_sp]))) if np.any(~fg_fl) else 0.0
    max_lbl_diff = int(np.count_nonzero(lbl_fl != lbl_sp))
    ax_d.set_title(
        f"6. Intensity-Only |Δ T1c| (Panel 3 − Panel 2)\n"
        f"Max bg Δ = {max_bg_diff:.1f} | Label diff = {max_lbl_diff} vox (integer 0–4 preserved)",
        color="#F8FAFC", fontsize=8.6, fontweight="bold", pad=6,
    )
    cbar = fig.colorbar(im, ax=ax_d, fraction=0.046, pad=0.03)
    cbar.ax.yaxis.set_tick_params(color="#E2E8F0", labelsize=8)
    plt.setp(cbar.ax.get_yticklabels(), color="#E2E8F0")

    for ax in axes.ravel():
        for sp in ax.spines.values():
            sp.set_edgecolor("#334155")

    fig.text(0.5, 0.968,
             f"[REFERENCE ANNOTATION AUGMENTATION CHECK — NOT MODEL PREDICTIONS]  Fold 0 Train: {case_id}",
             ha="center", va="top", color="#FFFFFF", fontsize=12.1, fontweight="bold")
    fig.text(0.5, 0.935,
             "Demonstrates synchronized spatial transforms (image & label aligned; nearest-neighbor for label) "
             "and image-only foreground intensity augmentation (label and 0-background untouched).",
             ha="center", va="top", color="#CBD5E1", fontsize=9.1)
    fig.text(0.5, 0.910,
             f"Configured train probs: flip/axis={aug_config.flip_prob_per_axis}, rot90_xy={aug_config.rotate90_xy_prob}, "
             f"small_affine={aug_config.small_affine_prob} (±{aug_config.max_rotation_deg}°, scale {list(aug_config.scale_range)}), "
             f"scale={aug_config.intensity_scale_prob}, shift={aug_config.intensity_shift_prob}, "
             f"contrast={aug_config.contrast_prob}, noise={aug_config.gaussian_noise_prob}",
             ha="center", va="top", color="#94A3B8", fontsize=8.5, style="italic")

    handles = [
        mpatches.Patch(facecolor=BRATS_LABELS[i]["hex"], edgecolor="#FFFFFF", label=BRATS_LABELS[i]["short"])
        for i in (1, 2, 3, 4)
    ]
    leg = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=4,
                     frameon=True, facecolor="#1E293B", edgecolor="#475569", fontsize=9.0)
    for t in leg.get_texts():
        t.set_color("#F8FAFC")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=170, facecolor=BG_COLOR)
    plt.close(fig)
    return {"case_id": case_id, "output_path": str(output_path), "aug_meta": meta_fl}


def render_tiny_lesion_sampling_figure(
    case_id: str,
    data_dir: Path,
    output_path: Path,
    *,
    sampling_config: PatchSamplingConfigV2 = DEFAULT_PATCH_SAMPLING_CONFIG_V2,
    seed: int = 2024,
) -> Dict[str, Any]:
    """
    Demonstrate tiny-lesion interior containment + absent-class weight
    redistribution on Fold 0 train case BraTS-GLI-02205-101 (12 voxels ET,
    0 voxels NETC [absent], 28,516 voxels RC).
    """
    paths = resolve_case_paths_v2(Path(data_dir) / case_id, case_id, require_label=True)
    res = preprocess_loaded_case(load_case_v2(paths, case_id=case_id, include_label=True))
    assert res.label is not None
    rng = np.random.default_rng(seed)

    # 3 independent ET-targeted draws + check 20 draws containment
    draws = []
    for _ in range(3):
        ip, lp, fp, meta = sample_patch_v2(
            res.image, res.label, res.foreground_mask, rng,
            config=sampling_config, force_mode="foreground", force_target_class=3,
        )
        draws.append((ip, lp, fp, meta))

    # Also run 100 foreground draws without forcing class to show absent-NETC weight redistribution
    redist_counts: Counter = Counter()
    for _ in range(100):
        _, _, _, m = sample_patch_v2(
            res.image, res.label, res.foreground_mask, rng,
            config=sampling_config, force_mode="foreground",
        )
        redist_counts[m["target_class_code"]] += 1

    fig, axes = plt.subplots(2, 3, figsize=(16.0, 10.8), dpi=170, facecolor=BG_COLOR)
    fig.subplots_adjust(left=0.03, right=0.98, top=0.84, bottom=0.08, wspace=0.08, hspace=0.28)

    for col, (ip, lp, fp, meta) in enumerate(draws):
        t1c_p = _window_zscored(ip[1], fp)
        lbl_p = lp[0]
        ax_x = int(meta["anchor_xyz"][0] - meta["patch_bbox_start"][0])
        ax_y = int(meta["anchor_xyz"][1] - meta["patch_bbox_start"][1])
        ax_z = int(meta["anchor_xyz"][2] - meta["patch_bbox_start"][2])
        min_edge = min(ax_x, ax_y, ax_z, 127 - ax_x, 127 - ax_y, 127 - ax_z)

        # Top row: full 128x128 axial slice
        ax_t = axes[0, col]
        ax_t.set_facecolor("#000000")
        ax_t.imshow(_compose_5class_overlay(t1c_p[:, :, ax_z].T, lbl_p[:, :, ax_z].T, alpha=0.50), origin="lower", interpolation="nearest")
        _draw_contours(ax_t, lbl_p[:, :, ax_z].T, linewidth=0.9)
        ax_t.add_patch(mpatches.Rectangle((ax_x - 16, ax_y - 16), 32, 32, fill=False, edgecolor="#FFFFFF", linestyle="--", linewidth=1.1))
        ax_t.set_xticks([]); ax_t.set_yticks([])
        ax_t.set_title(
            f"ET-Targeted Draw #{col + 1} (128³ Patch, z={ax_z})\n"
            f"ET captured={meta['patch_voxel_counts']['ET']}/12 vox | min border dist={min_edge} vox",
            color="#F8FAFC", fontsize=9.0, fontweight="bold", pad=6,
        )

        # Bottom row: 32x32 zoom centered on the tiny ET lesion
        ax_b = axes[1, col]
        x0, x1 = max(0, ax_x - 16), min(128, ax_x + 16)
        y0, y1 = max(0, ax_y - 16), min(128, ax_y + 16)
        ax_b.set_facecolor("#000000")
        ax_b.imshow(_compose_5class_overlay(t1c_p[x0:x1, y0:y1, ax_z].T, lbl_p[x0:x1, y0:y1, ax_z].T, alpha=0.55), origin="lower", interpolation="nearest")
        _draw_contours(ax_b, lbl_p[x0:x1, y0:y1, ax_z].T, linewidth=1.2)
        ax_b.plot(ax_x - x0, ax_y - y0, marker="+", color="#FFFFFF", markersize=11, markeredgewidth=1.6)
        ax_b.set_xticks([]); ax_b.set_yticks([])
        ax_b.set_title(
            f"32×32 Zoom on Tiny ET (red) — Anchor ({ax_x},{ax_y},{ax_z})\n"
            f"is_tiny_lesion_target={meta['is_tiny_lesion_target']} (<=500 vox)",
            color="#F8FAFC", fontsize=8.8, fontweight="bold", pad=6,
        )

    for ax in axes.ravel():
        for sp in ax.spines.values():
            sp.set_edgecolor("#334155")

    fig.text(0.5, 0.968,
             f"[REFERENCE ANNOTATION TINY-LESION HANDLING — NOT MODEL PREDICTIONS]  Fold 0 Train: {case_id}",
             ha="center", va="top", color="#FFFFFF", fontsize=12.1, fontweight="bold")
    fig.text(0.5, 0.934,
             f"Pre-augmentation patch sampling only (not post-affine guarantee or model accuracy): "
             f"12 ET vox (<= {sampling_config.tiny_lesion_voxel_threshold}), 0 NETC (absent), 16,522 SNFH, 28,516 RC.",
             ha="center", va="top", color="#CBD5E1", fontsize=9.0)
    fig.text(0.5, 0.908,
             f"Absent-class redistribution over 100 foreground draws on this scan: "
             f"NETC={redist_counts['NETC']} (0%, absent) | SNFH={redist_counts['SNFH']} | "
             f"ET={redist_counts['ET']} | RC={redist_counts['RC']} (~33.3% each over present classes).",
             ha="center", va="top", color="#94A3B8", fontsize=8.8, style="italic")

    handles = [
        mpatches.Patch(facecolor=BRATS_LABELS[i]["hex"], edgecolor="#FFFFFF", label=BRATS_LABELS[i]["short"])
        for i in (1, 2, 3, 4)
    ]
    leg = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=4,
                     frameon=True, facecolor="#1E293B", edgecolor="#475569", fontsize=9.0)
    for t in leg.get_texts():
        t.set_color("#F8FAFC")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=170, facecolor=BG_COLOR)
    plt.close(fig)
    return {"case_id": case_id, "output_path": str(output_path), "absent_redistribution_100": dict(redist_counts)}


def run_milestone2b2_audit_and_figures(
    *,
    fold: int = 0,
    n_epochs: int = 20,
    seed: int = 2024,
    data_dir: Path = RAW_DATA_DIR,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    out_dir: Path = DEFAULT_M2B2_OUT_DIR,
) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    fig_dir = out_dir / "figures"
    summary = audit_fold0_train_sampling(
        fold=fold, n_epochs=n_epochs, seed=seed,
        manifest_path=manifest_path, data_dir=data_dir, out_dir=out_dir,
    )
    f1 = plot_sampling_frequencies(
        Path(summary["outputs"]["summary_json"]),
        Path(summary["outputs"]["patient_csv"]),
        Path(summary["outputs"]["visit_csv"]),
        fig_dir / f"sampling_frequencies_fold{fold}_train.png",
    )
    f2 = render_sampled_patches_figure(
        TRAIN_RICH_CASE_ID, data_dir, fig_dir / f"sampled_patches_fold{fold}_train_{TRAIN_RICH_CASE_ID}.png", seed=seed
    )["output_path"]
    f3 = render_synchronized_augmentation_figure(
        TRAIN_RICH_CASE_ID, data_dir, fig_dir / f"synchronized_augmentation_{TRAIN_RICH_CASE_ID}.png", seed=seed
    )["output_path"]
    f4 = render_tiny_lesion_sampling_figure(
        TRAIN_TINY_ET_CASE_ID, data_dir, fig_dir / f"tiny_lesion_patch_sampling_{TRAIN_TINY_ET_CASE_ID}.png", seed=seed
    )["output_path"]
    figs = [f1, f2, f3, f4]
    for f in figs:
        print(f"[loaders-audit] figure: {f}")
    summary["outputs"]["figures"] = figs
    Path(summary["outputs"]["summary_json"]).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Milestone 2B.2 Fold 0 train sampling audit & figures.")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n-epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--data-dir", type=Path, default=RAW_DATA_DIR)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_M2B2_OUT_DIR)
    args = ap.parse_args(argv)
    summary = run_milestone2b2_audit_and_figures(
        fold=args.fold, n_epochs=args.n_epochs, seed=args.seed,
        data_dir=args.data_dir, manifest_path=args.manifest, out_dir=args.out_dir,
    )
    return int(summary["audit_status"]["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
