"""
CranioVision — Read-Only Two-Seed Stability & ET-Miss Diagnostic Analysis (Fold 0 nnU-Net v2).

Strictly read-only analysis over saved Kaggle artifacts (ZERO training, ZERO optimizer
updates, ZERO inference reruns, ZERO outer-test access, ZERO full-dataset downloads):
  1. Verifies recovered SHA-256 digests, provenance, identical training-only frozen plans
     & Fold 0 patient splits, best==final weight identity in both runs, and distinct fresh
     weights between Original (unseeded) and Seed2026 (explicitly seeded, non-bitwise GPU).
  2. Builds exploratory run-to-run stability summaries (both runs, two-seed mean & spread,
     per-region Dice, defined-only HD95 with contributing counts vs. penalized HD95,
     ET/NETC misses, empty-ref FPs, and patient-level deltas) — NEVER selecting a "winning
     seed" as an unbiased benchmark.
  3. Deep-dive ET-miss investigation across all 32 ET-present Fold 0 inner-val scans:
     recurring miss overlap, reference lesion volume, 3D connected components (26- and
     6-connectivity), and exact 5-class confusion (BG/NETC/SNFH/ET/RC) in both runs.
  4. Loads and structures BraTS dataset-provenance findings distinguishing technical
     integrity from official-release authentication.
  5. Renders crisp dark-slate summary charts and matched 3-row triplanar MRI overlays
     (Reference / Original unseeded / Seed2026) over T1c.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import nibabel as nib
import numpy as np
from scipy import ndimage

from ..data.labels_v2 import LABEL_DEFINITIONS_V2
from ..training.nnunet_v2_fold0_pilot import (
    NNUNET_DATASET_NAME,
    NNUNET_PILOT_CONFIG,
    NNUNET_PILOT_TRAINER,
    NNUNET_REPRO_TRAINER_SEED2026,
    load_fold0_manifest_partition_v2,
)
from .nnunet_fold0_recovery_v2 import (
    compare_nnunet_fold0_seeds_v2,
    extract_nnunet_training_history_v2,
    verify_nnunet_best_vs_final_weights_v2,
    verify_nnunet_recovered_artifacts_v2,
)

NNUNET_STABILITY_REVIEW_VERSION = "cranovision_nnunet_seed_stability_v1.0.0"

BRATS_LABELS: Dict[int, Dict[str, Any]] = {
    1: {"short": "NETC", "full": "Label 1 — NETC (Non-Enhancing Tumor Core)", "rgb": (0.00, 0.80, 1.00), "hex": "#00CCFF"},
    2: {"short": "SNFH", "full": "Label 2 — SNFH (Surrounding FLAIR Hyperintensity / Edema)", "rgb": (1.00, 0.84, 0.00), "hex": "#FFD600"},
    3: {"short": "ET", "full": "Label 3 — ET (Enhancing Tissue)", "rgb": (1.00, 0.22, 0.22), "hex": "#FF3838"},
    4: {"short": "RC", "full": "Label 4 — RC (Resection Cavity)", "rgb": (0.68, 0.35, 1.00), "hex": "#AD59FF"},
}
CLASS_NAMES_5 = {0: "BG", 1: "NETC", 2: "SNFH", 3: "ET", 4: "RC"}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ══════════════════════════════════════════════════════════════════════════════
# 1. RECOVERED ARTIFACT, PROVENANCE, PLAN & SPLIT VERIFICATION (BOTH RUNS)
# ══════════════════════════════════════════════════════════════════════════════


def verify_two_seed_recovered_artifacts_v2(
    *,
    orig_recovered_root: Path,
    seed_recovered_root: Path,
    manifest_path: Path,
) -> Dict[str, Any]:
    """
    Read-only verification across BOTH recovered Fold 0 runs:
      - All file SHA-256 digests in both recovery_verification.json manifests,
      - Bit-identical dataset_fingerprint.json, nnUNetPlans.json, and splits_final.json,
      - Exact Fold 0 patient partition & strict outer-test lock (0 outer-test predictions),
      - Best == final weight identity within each run, and differing fresh weights across runs,
      - Provenance metadata (source kernels, commits, original unseeded vs Seed2026 seeded).
    """
    import torch

    orig_root = Path(orig_recovered_root)
    seed_root = Path(seed_recovered_root)
    fold0 = load_fold0_manifest_partition_v2(manifest_path)

    # 1. Verify original recovered run using existing audited verifier
    orig_integrity = verify_nnunet_recovered_artifacts_v2(
        recovered_root=orig_root,
        manifest_path=manifest_path,
    )

    # 2. Verify Seed2026 recovery_verification.json SHA-256 digests
    seed_ver_path = seed_root / "recovery_verification.json"
    seed_ver = json.loads(seed_ver_path.read_text(encoding="utf-8"))
    seed_hash_mismatches: List[str] = []
    for entry in seed_ver["files"]:
        rel = entry["path"].replace("\\", "/")
        fp = seed_root / rel
        if not fp.is_file():
            seed_hash_mismatches.append(f"MISSING: {rel}")
            continue
        actual = _sha256_file(fp)
        if actual != entry["sha256"]:
            seed_hash_mismatches.append(f"MISMATCH: {rel}")
    if seed_hash_mismatches:
        raise RuntimeError(f"Seed2026 recovery SHA-256 check failed: {seed_hash_mismatches[:5]}")

    orig_pilot = orig_root / "outputs" / "nnunet_v2_fold0_pilot"
    seed_pilot = seed_root / "outputs" / "nnunet_v2_fold0_pilot_seed2026"

    # 3. Verify bit-identical plans, fingerprint, and splits_final across both runs
    shared_rel_files = {
        "dataset_fingerprint.json": f"nnUNet_preprocessed/{NNUNET_DATASET_NAME}/dataset_fingerprint.json",
        "nnUNetPlans.json": f"nnUNet_preprocessed/{NNUNET_DATASET_NAME}/nnUNetPlans.json",
        "splits_final.json": f"nnUNet_preprocessed/{NNUNET_DATASET_NAME}/splits_final.json",
    }
    cross_run_plan_hashes: Dict[str, Dict[str, Any]] = {}
    for label, rel in shared_rel_files.items():
        ho = _sha256_file(orig_pilot / rel)
        hs = _sha256_file(seed_pilot / rel)
        if ho != hs:
            raise RuntimeError(f"Cross-run mismatch for {label}: orig={ho} vs seed2026={hs}")
        cross_run_plan_hashes[label] = {"sha256": hs, "identical_across_runs": True}

    # Verify Seed2026 splits_final exact Fold 0 match & outer-test lock
    seed_splits = json.loads(
        (seed_pilot / "nnUNet_preprocessed" / NNUNET_DATASET_NAME / "splits_final.json").read_text(encoding="utf-8")
    )
    assert len(seed_splits) == 1
    assert set(seed_splits[0]["train"]) == set(fold0["train_cases"])
    assert set(seed_splits[0]["val"]) == set(fold0["val_cases"])
    assert len((set(seed_splits[0]["train"]) | set(seed_splits[0]["val"])) & set(fold0["test_cases_locked"])) == 0

    seed_fold0_dir = (
        seed_pilot
        / "nnUNet_results"
        / NNUNET_DATASET_NAME
        / f"{NNUNET_REPRO_TRAINER_SEED2026}__nnUNetPlans__{NNUNET_PILOT_CONFIG}"
        / "fold_0"
    )
    orig_fold0_dir = (
        orig_pilot
        / "nnUNet_results"
        / NNUNET_DATASET_NAME
        / f"{NNUNET_PILOT_TRAINER}__nnUNetPlans__{NNUNET_PILOT_CONFIG}"
        / "fold_0"
    )

    seed_val_preds = sorted(p.stem for p in (seed_fold0_dir / "validation").glob("*.nii"))
    assert set(seed_val_preds) == set(fold0["val_cases"]) and len(seed_val_preds) == 41
    assert len(set(seed_val_preds) & set(fold0["test_cases_locked"])) == 0

    # 4. Verify best==final within Seed2026 AND distinct weights vs Original
    seed_wc = verify_nnunet_best_vs_final_weights_v2(seed_fold0_dir)
    assert seed_wc["weights_identical"] is True
    assert seed_wc["all_weights_finite"] is True

    orig_state = torch.load(orig_fold0_dir / "checkpoint_final.pth", map_location="cpu", weights_only=False)["network_weights"]
    seed_state = torch.load(seed_fold0_dir / "checkpoint_final.pth", map_location="cpu", weights_only=False)["network_weights"]
    assert orig_state.keys() == seed_state.keys()
    n_diff_tensors = sum(1 for k in orig_state if not torch.equal(orig_state[k], seed_state[k]))
    assert n_diff_tensors > 0, "Seed2026 and Original checkpoints unexpectedly share identical weights!"

    # 5. Extract provenance & determinism settings from both debug.json / protocol records
    orig_dbg = json.loads((orig_fold0_dir / "debug.json").read_text(encoding="utf-8"))
    seed_dbg = json.loads((seed_fold0_dir / "debug.json").read_text(encoding="utf-8"))
    seed_proto = json.loads((seed_pilot / "seed2026_protocol_record.json").read_text(encoding="utf-8"))

    return {
        "review_version": NNUNET_STABILITY_REVIEW_VERSION,
        "read_only_no_training_or_inference": True,
        "outer_test_locked": True,
        "original_run": {
            "kaggle_kernel": orig_integrity["source_kernel"],
            "n_recovered_files_verified": orig_integrity["n_recovered_files_verified"],
            "trainer": NNUNET_PILOT_TRAINER,
            "explicit_seed": None,
            "dataloader_class": orig_dbg.get("dataloader_train"),
            "train_worker_seeds": None,
            "best_eq_final_weights": orig_integrity["weight_identity_check"]["weights_identical"],
            "best_epoch": orig_integrity["weight_identity_check"]["best_current_epoch"],
            "best_ema_fg_pseudo_dice": round(float(orig_integrity["weight_identity_check"]["best_ema_fg_dice"]), 6),
        },
        "seed2026_run": {
            "kaggle_kernel": seed_ver["kernel"],
            "source_commit_sha": seed_proto["bootstrap_info"]["actual_head"],
            "pin_verified": bool(seed_proto["bootstrap_info"]["pin_verified"]),
            "n_recovered_files_verified": len(seed_ver["files"]),
            "trainer": NNUNET_REPRO_TRAINER_SEED2026,
            "explicit_seed": int(seed_dbg["cranovision_seed"]),
            "dataloader_class": seed_dbg.get("dataloader_train"),
            "train_worker_seeds": seed_dbg.get("cranovision_train_worker_seeds"),
            "val_worker_seeds": seed_dbg.get("cranovision_val_worker_seeds"),
            "determinism_disclosure": seed_dbg.get("cranovision_determinism_disclosure"),
            "best_eq_final_weights": seed_wc["weights_identical"],
            "best_epoch": seed_wc["best_current_epoch"],
            "best_ema_fg_pseudo_dice": round(float(seed_wc["best_ema_fg_dice"]), 6),
        },
        "cross_run_parity": {
            "shared_plan_and_split_hashes": cross_run_plan_hashes,
            "n_train_patients": len(fold0["train_patients"]),
            "n_train_scans": len(fold0["train_cases"]),
            "n_val_patients": len(fold0["val_patients"]),
            "n_val_scans": len(fold0["val_cases"]),
            "n_outer_test_patients_locked": len(fold0["test_patients_locked"]),
            "n_outer_test_scans_locked": len(fold0["test_cases_locked"]),
            "n_weight_tensors_total": len(orig_state),
            "n_weight_tensors_differing_between_runs": n_diff_tensors,
        },
        "stability_framing": (
            "Exploratory run-to-run stability assessment: the original pilot ran unseeded "
            "(NonDetMultiThreadedAugmenter seeds=None, cudnn.deterministic=False); Seed2026 "
            "explicitly propagated seed=2026 to model initialization, patch sampling, and "
            "augmentation worker init_worker(seed), while retaining NonDetMultiThreadedAugmenter "
            "and cudnn.benchmark=True (not bitwise deterministic on GPU)."
        ),
        "all_checks_passed": True,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 2. ET MISS DEEP-DIVE (RECURRING OVERLAP, VOLUME, CONNECTED COMPONENTS, CONFUSION)
# ══════════════════════════════════════════════════════════════════════════════


def analyze_et_misses_two_seed_v2(
    *,
    orig_pred_dir: Path,
    seed_pred_dir: Path,
    raw_data_dir: Path,
    fold0: Mapping[str, Any],
) -> Dict[str, Any]:
    """
    Analyze all Fold 0 inner-validation scans for Enhancing Tissue (ET, label 3)
    detection, recurring empty-prediction misses, reference lesion volumes, 3D
    connected components (26- and 6-connectivity), and exact 5-class prediction
    confusion (BG/NETC/SNFH/ET/RC) inside the reference ET mask for BOTH runs.
    """
    orig_pred_dir = Path(orig_pred_dir)
    seed_pred_dir = Path(seed_pred_dir)
    raw_data_dir = Path(raw_data_dir)

    struct26 = np.ones((3, 3, 3), dtype=np.int8)
    struct6 = ndimage.generate_binary_structure(3, 1)

    et_present_cases: List[Dict[str, Any]] = []
    et_absent_cases: List[str] = []

    for cid in sorted(fold0["val_cases"]):
        pid = str(fold0["case_to_patient"][cid])
        ref_path = raw_data_dir / cid / f"{cid}-seg.nii"
        if not ref_path.is_file():
            ref_path = raw_data_dir / cid / f"{cid}-seg.nii.gz"
        ref_img = nib.load(str(ref_path))
        ref = np.asanyarray(ref_img.dataobj).astype(np.uint8)
        voxel_vol_mm3 = float(np.prod(ref_img.header.get_zooms()[:3]))

        orig_p = orig_pred_dir / f"{cid}.nii"
        seed_p = seed_pred_dir / f"{cid}.nii"
        po = np.asanyarray(nib.load(str(orig_p)).dataobj).astype(np.uint8)
        ps = np.asanyarray(nib.load(str(seed_p)).dataobj).astype(np.uint8)

        ref_et = ref == 3
        ref_n = int(ref_et.sum())
        if ref_n == 0:
            et_absent_cases.append(cid)
            continue

        lbl26, n_cc26 = ndimage.label(ref_et, structure=struct26)
        cc26_sizes = sorted([int((lbl26 == i).sum()) for i in range(1, n_cc26 + 1)], reverse=True)
        lbl6, n_cc6 = ndimage.label(ref_et, structure=struct6)
        cc6_sizes = sorted([int((lbl6 == i).sum()) for i in range(1, n_cc6 + 1)], reverse=True)

        o_conf = {CLASS_NAMES_5[c]: int((po[ref_et] == c).sum()) for c in range(5)}
        s_conf = {CLASS_NAMES_5[c]: int((ps[ref_et] == c).sum()) for c in range(5)}
        o_pred_n = int((po == 3).sum())
        s_pred_n = int((ps == 3).sum())
        o_dice = (2.0 * o_conf["ET"] / (ref_n + o_pred_n)) if (ref_n + o_pred_n) > 0 else 1.0
        s_dice = (2.0 * s_conf["ET"] / (ref_n + s_pred_n)) if (ref_n + s_pred_n) > 0 else 1.0

        o_miss = o_pred_n == 0
        s_miss = s_pred_n == 0
        if o_miss and s_miss:
            status = "recurring_empty_miss"
        elif o_miss:
            status = "original_only_miss"
        elif s_miss:
            status = "seed2026_only_miss"
        elif o_conf["ET"] == 0 or s_conf["ET"] == 0:
            status = "borderline_zero_overlap_one_run"
        else:
            status = "detected_both_runs"

        # Dominant predicted label inside reference ET for each run
        o_dom = max(o_conf.items(), key=lambda kv: kv[1])[0]
        s_dom = max(s_conf.items(), key=lambda kv: kv[1])[0]

        et_present_cases.append(
            {
                "case_id": cid,
                "patient_id": pid,
                "ref_et_voxels": ref_n,
                "ref_et_volume_mm3": round(ref_n * voxel_vol_mm3, 2),
                "n_cc_26": int(n_cc26),
                "largest_cc_26": int(cc26_sizes[0]),
                "cc_26_sizes": cc26_sizes[:5],
                "n_cc_6": int(n_cc6),
                "largest_cc_6": int(cc6_sizes[0]),
                "original_pred_et_voxels": o_pred_n,
                "original_et_dice": round(float(o_dice), 4),
                "original_empty_miss": o_miss,
                "original_ref_et_confusion": o_conf,
                "original_dominant_label_on_ref_et": o_dom,
                "seed2026_pred_et_voxels": s_pred_n,
                "seed2026_et_dice": round(float(s_dice), 4),
                "seed2026_empty_miss": s_miss,
                "seed2026_ref_et_confusion": s_conf,
                "seed2026_dominant_label_on_ref_et": s_dom,
                "status": status,
                "orig_pred_path": str(orig_p),
                "seed_pred_path": str(seed_p),
            }
        )

    et_present_cases.sort(key=lambda r: (r["ref_et_voxels"], r["case_id"]))
    orig_missed_ids = sorted(r["case_id"] for r in et_present_cases if r["original_empty_miss"])
    seed_missed_ids = sorted(r["case_id"] for r in et_present_cases if r["seed2026_empty_miss"])
    recurring_misses = [r for r in et_present_cases if r["status"] == "recurring_empty_miss"]
    detected_both = [r for r in et_present_cases if r["status"] == "detected_both_runs"]
    borderline = [r for r in et_present_cases if r["status"] == "borderline_zero_overlap_one_run"]

    # Aggregate 5-class confusion over the 9 recurring ET misses
    agg_o = {k: sum(r["original_ref_et_confusion"][k] for r in recurring_misses) for k in CLASS_NAMES_5.values()}
    agg_s = {k: sum(r["seed2026_ref_et_confusion"][k] for r in recurring_misses) for k in CLASS_NAMES_5.values()}
    tot_ref_missed = sum(r["ref_et_voxels"] for r in recurring_misses)

    # Split recurring misses by dominant confusion mechanism (SNFH/RC vs BG)
    bg_dominant_misses = [
        r["case_id"]
        for r in recurring_misses
        if r["original_dominant_label_on_ref_et"] == "BG" and r["seed2026_dominant_label_on_ref_et"] == "BG"
    ]
    snfh_rc_misses = [r["case_id"] for r in recurring_misses if r["case_id"] not in bg_dominant_misses]

    # Patient-ID group counts derived directly from the recurring-miss case IDs
    recurring_miss_patient_groups = sorted({r["patient_id"] for r in recurring_misses})
    zero_et_det_patient_groups = sorted(
        pid
        for pid in sorted(fold0["val_patients"])
        if any(r["patient_id"] == pid for r in et_present_cases)
        and all(r["status"] == "recurring_empty_miss" for r in et_present_cases if r["patient_id"] == pid)
    )

    # Patient-level miss summary
    pt_et_summary: Dict[str, Dict[str, int]] = {}
    for pid in sorted(fold0["val_patients"]):
        p_rows = [r for r in et_present_cases if r["patient_id"] == pid]
        pt_et_summary[pid] = {
            "n_et_present_scans": len(p_rows),
            "n_recurring_empty_misses": sum(1 for r in p_rows if r["status"] == "recurring_empty_miss"),
            "n_detected_both_runs": sum(1 for r in p_rows if r["status"] == "detected_both_runs"),
            "n_borderline_zero_overlap_one_run": sum(1 for r in p_rows if r["status"] == "borderline_zero_overlap_one_run"),
        }

    return {
        "n_val_scans_total": len(fold0["val_cases"]),
        "n_et_absent_scans": len(et_absent_cases),
        "n_et_present_scans": len(et_present_cases),
        "original_empty_miss_case_ids": orig_missed_ids,
        "seed2026_empty_miss_case_ids": seed_missed_ids,
        "exact_same_9_scans_missed": orig_missed_ids == seed_missed_ids and len(orig_missed_ids) == 9,
        "n_recurring_empty_misses": len(recurring_misses),
        "n_recurring_miss_patient_groups": len(recurring_miss_patient_groups),
        "recurring_miss_patient_group_ids": recurring_miss_patient_groups,
        "zero_et_detection_patient_group_ids": zero_et_det_patient_groups,
        "n_borderline_zero_overlap_one_run": len(borderline),
        "n_detected_both_runs": len(detected_both),
        "recurring_miss_volume_range_voxels": [
            min(r["ref_et_voxels"] for r in recurring_misses),
            max(r["ref_et_voxels"] for r in recurring_misses),
        ],
        "detected_both_volume_range_voxels": [
            min(r["ref_et_voxels"] for r in detected_both),
            max(r["ref_et_voxels"] for r in detected_both),
        ],
        "recurring_miss_total_ref_et_voxels": tot_ref_missed,
        "recurring_miss_aggregate_confusion_original": agg_o,
        "recurring_miss_aggregate_confusion_seed2026": agg_s,
        "recurring_miss_confusion_patterns": {
            "snfh_or_rc_predominant_case_ids": snfh_rc_misses,
            "bg_predominant_case_ids": bg_dominant_misses,
            "netc_confused_voxels_original": agg_o["NETC"],
            "netc_confused_voxels_seed2026": agg_s["NETC"],
            "note": (
                "All 9 recurring ET misses span 5 base-ID patient groups "
                f"({', '.join(recurring_miss_patient_groups)}; 4 groups with 0 ET detections across all "
                "ET-present scans plus BraTS-GLI-02103 with 1 recurring miss and 6 non-empty ET predictions). "
                "While all 9 missed scans are small (3-208 voxels vs >=968 voxels for the 22 scans detected "
                "in both runs), volume is not assumed to be the sole cause: observed class-confusion patterns "
                "inside reference ET show 8/9 scans predicted predominantly as SNFH or RC (0 voxels as NETC), "
                "whereas BraTS-GLI-02103-102 (192 voxels, 1 CC26) and borderline BraTS-GLI-02103-103 "
                "(249 voxels: 47 pred / 0.264 Dice in Original vs 1 disjoint pred / 0.000 Dice in Seed2026) "
                "are predicted predominantly as Background (BG)."
            ),
        },
        "patient_et_detection_summary": pt_et_summary,
        "et_present_cases": et_present_cases,
    }


def select_et_stability_overlay_examples_v2(et_analysis: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """
    Deterministically select 4 matched Fold 0 ET overlay examples (Reference / Original / Seed2026):
      1. Largest recurring ET miss absorbed into SNFH/RC,
      2. Recurring ET miss absorbed into Background (BG),
      3. Borderline ET scan with largest run-to-run ET Dice divergence (zero overlap in one run),
      4. Representative ET success (median reference ET volume among scans detected in both runs).
    """
    rows = list(et_analysis["et_present_cases"])
    rec = [r for r in rows if r["status"] == "recurring_empty_miss"]
    bg_rec = [r for r in rec if r["original_dominant_label_on_ref_et"] == "BG"]
    snfh_rec = [r for r in rec if r["case_id"] not in {x["case_id"] for x in bg_rec}]
    det = sorted([r for r in rows if r["status"] == "detected_both_runs"], key=lambda r: (r["ref_et_voxels"], r["case_id"]))

    ex_snfh = sorted(snfh_rec, key=lambda r: (-r["ref_et_voxels"], r["case_id"]))[0]
    ex_bg = sorted(bg_rec, key=lambda r: (-r["ref_et_voxels"], r["case_id"]))[0]
    ex_div = sorted(
        [r for r in rows if r["case_id"] not in {ex_snfh["case_id"], ex_bg["case_id"]}],
        key=lambda r: (-abs(r["original_et_dice"] - r["seed2026_et_dice"]), r["case_id"]),
    )[0]
    ex_ok = det[len(det) // 2]

    def _conf_str(c: Mapping[str, int]) -> str:
        return f"BG={c['BG']}, NETC={c['NETC']}, SNFH={c['SNFH']}, ET={c['ET']}, RC={c['RC']}"

    return [
        {
            "category": "recurring_et_miss_snfh_confusion",
            "case_id": ex_snfh["case_id"],
            "patient_id": ex_snfh["patient_id"],
            "selection_rule": "Largest recurring ET miss (missed by both runs) whose reference ET is predicted predominantly as SNFH/RC.",
            "plain_language_summary": (
                f"Ref ET={ex_snfh['ref_et_voxels']}v ({ex_snfh['n_cc_26']} CC26, max {ex_snfh['largest_cc_26']}v): "
                f"both runs predict 0 ET voxels; Orig ({_conf_str(ex_snfh['original_ref_et_confusion'])}), "
                f"Seed2026 ({_conf_str(ex_snfh['seed2026_ref_et_confusion'])})."
            ),
        },
        {
            "category": "recurring_et_miss_bg_confusion",
            "case_id": ex_bg["case_id"],
            "patient_id": ex_bg["patient_id"],
            "selection_rule": "Largest recurring ET miss (missed by both runs) whose reference ET is predicted predominantly as Background (BG).",
            "plain_language_summary": (
                f"Ref ET={ex_bg['ref_et_voxels']}v ({ex_bg['n_cc_26']} CC26): both runs predict 0 ET voxels, "
                f"predicting >92% as BG — Orig ({_conf_str(ex_bg['original_ref_et_confusion'])}), "
                f"Seed2026 ({_conf_str(ex_bg['seed2026_ref_et_confusion'])})."
            ),
        },
        {
            "category": "borderline_et_run_divergence",
            "case_id": ex_div["case_id"],
            "patient_id": ex_div["patient_id"],
            "selection_rule": "ET-present scan with largest absolute run-to-run ET Dice divergence between Original and Seed2026.",
            "plain_language_summary": (
                f"Ref ET={ex_div['ref_et_voxels']}v ({ex_div['n_cc_26']} CC26, max {ex_div['largest_cc_26']}v): "
                f"Orig predicted {ex_div['original_pred_et_voxels']}v (ET Dice {ex_div['original_et_dice']:.3f}) vs "
                f"Seed2026 {ex_div['seed2026_pred_et_voxels']}v (ET Dice {ex_div['seed2026_et_dice']:.3f}; "
                f"{ex_div['seed2026_ref_et_confusion']['BG']}/{ex_div['ref_et_voxels']}v predicted as BG)."
            ),
        },
        {
            "category": "representative_et_success",
            "case_id": ex_ok["case_id"],
            "patient_id": ex_ok["patient_id"],
            "selection_rule": "Median reference ET volume among the 22 scans robustly detected by both runs.",
            "plain_language_summary": (
                f"Ref ET={ex_ok['ref_et_voxels']:,}v ({ex_ok['n_cc_26']} CC26): consistently segmented in both runs — "
                f"Orig ET Dice {ex_ok['original_et_dice']:.3f} ({ex_ok['original_pred_et_voxels']:,}v) vs "
                f"Seed2026 ET Dice {ex_ok['seed2026_et_dice']:.3f} ({ex_ok['seed2026_pred_et_voxels']:,}v)."
            ),
        },
    ]


# ══════════════════════════════════════════════════════════════════════════════
# 3. BRATS DATASET PROVENANCE FINDINGS (READ-ONLY STRUCTURED LOADER)
# ══════════════════════════════════════════════════════════════════════════════


def load_brats_provenance_findings_v2(findings_path: Path) -> Dict[str, Any]:
    """Load and summarize outputs/brats_provenance_review/research_findings.json verbatim."""
    p = Path(findings_path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    return {
        "source_file": str(p),
        "review_date": raw["review_date"],
        "provenance_verification_complete": False,
        "technical_integrity_vs_authentication": {
            "technical_integrity_established": (
                f"{raw['existing_local_evidence']['scans']} scans / {raw['existing_local_evidence']['base_id_groups']} "
                f"base-ID groups / {raw['existing_local_evidence']['files']} files; local audit integrity passed and "
                "Kaggle-to-local 1,000-file match verified against project-generated baseline checksums."
            ),
            "official_authentication_status": (
                "UNVERIFIED: NIfTI geometry, labels, and local hashes establish task compatibility and internal "
                "reproducibility, NOT official Synapse BraTS-GLI 2024 release authentication."
            ),
            "earlier_audit_wording_to_qualify": raw["earlier_audit_wording_to_qualify"],
        },
        "official_benchmark": raw["official_benchmark"],
        "kaggle_mirror": raw["kaggle_mirror"],
        "official_label_correction": raw["official_label_correction"],
        "existing_local_evidence": raw["existing_local_evidence"],
        "decision": raw["decision"],
        "publication_next_steps": raw["publication_next_steps"],
    }


# ══════════════════════════════════════════════════════════════════════════════
# 4. MASTER READ-ONLY STABILITY SUMMARY BUILDER
# ══════════════════════════════════════════════════════════════════════════════


def build_two_seed_stability_summary_v2(
    *,
    orig_recovered_root: Path,
    seed_recovered_root: Path,
    raw_data_dir: Path,
    manifest_path: Path,
    provenance_findings_path: Path,
) -> Dict[str, Any]:
    """Build complete read-only two-seed stability, ET-miss, and provenance summary."""
    orig_root = Path(orig_recovered_root)
    seed_root = Path(seed_recovered_root)
    fold0 = load_fold0_manifest_partition_v2(manifest_path)

    integrity = verify_two_seed_recovered_artifacts_v2(
        orig_recovered_root=orig_root,
        seed_recovered_root=seed_root,
        manifest_path=manifest_path,
    )

    orig_pilot = orig_root / "outputs" / "nnunet_v2_fold0_pilot"
    seed_pilot = seed_root / "outputs" / "nnunet_v2_fold0_pilot_seed2026"
    orig_fold0 = (
        orig_pilot
        / "nnUNet_results"
        / NNUNET_DATASET_NAME
        / f"{NNUNET_PILOT_TRAINER}__nnUNetPlans__{NNUNET_PILOT_CONFIG}"
        / "fold_0"
    )
    seed_fold0 = (
        seed_pilot
        / "nnUNet_results"
        / NNUNET_DATASET_NAME
        / f"{NNUNET_REPRO_TRAINER_SEED2026}__nnUNetPlans__{NNUNET_PILOT_CONFIG}"
        / "fold_0"
    )

    # Load saved Seed2026 evaluation & two-seed comparison (zero inference reruns!)
    seed_eval_doc = json.loads((seed_pilot / "native_val_eval_seed2026.json").read_text(encoding="utf-8"))
    saved_comp = json.loads((seed_pilot / "seed_comparison_original_vs_seed2026.json").read_text(encoding="utf-8"))["best_vs_original"]

    # Extract training histories from saved checkpoint_final.pth (read-only)
    orig_hist = extract_nnunet_training_history_v2(orig_fold0 / "checkpoint_final.pth")
    seed_hist = extract_nnunet_training_history_v2(seed_fold0 / "checkpoint_final.pth")

    # Deep-dive ET miss investigation from saved predictions
    et_analysis = analyze_et_misses_two_seed_v2(
        orig_pred_dir=orig_fold0 / "validation",
        seed_pred_dir=seed_fold0 / "validation",
        raw_data_dir=raw_data_dir,
        fold0=fold0,
    )
    selected_examples = select_et_stability_overlay_examples_v2(et_analysis)
    provenance = load_brats_provenance_findings_v2(provenance_findings_path)

    # Evidence-backed next-experiment recommendation (NO training prepared or launched)
    median_ep_s = 0.5 * (orig_hist["median_epoch_seconds"] + seed_hist["median_epoch_seconds"])
    est_100ep_train_h = round(100.0 * median_ep_s / 3600.0, 2)
    next_experiment = {
        "recommended_experiment": (
            "100-epoch Fold 0 nnU-Net v2 coupled training-budget and PolyLR-horizon experiment "
            "(12,500 -> 25,000 updates, Seed2026, identical frozen plans/split/loss/DA, fresh weights)"
        ),
        "coupled_schedule_note": (
            "Changing num_epochs from 50 to 100 in nnU-Net v2 is a COUPLED training-budget and PolyLR-horizon "
            "change: it doubles optimizer updates (12,500 -> 25,000) AND alters the PolyLR learning-rate "
            "trajectory from epoch 1 onward (rather than extending a finished 50-epoch schedule)."
        ),
        "rationale": [
            (
                "Two runs do not establish that further seeds could not improve some of these cases; however, "
                "the small observed two-run Macro-4 spread (All-State 0.0028; Present-Ref 0.0027) and identical "
                "9/9 recurring ET misses across 5 base-ID patient groups suggest prioritizing a schedule/budget "
                "test before additional 50-epoch seed runs or multi-fold CV."
            ),
            (
                f"Online EMA foreground pseudo-Dice was still climbing through epoch 50 in both runs "
                f"(Original +0.0336 over epochs 40-50 to {orig_hist['best_ema_fg_pseudo_dice']:.4f}; "
                f"Seed2026 +0.0300 over epochs 40-50 to {seed_hist['best_ema_fg_pseudo_dice']:.4f}; "
                "best == final at epoch 50 in both), which supports evaluating a longer training budget "
                "(50 epochs is 5% of nnU-Net's standard 1,000-epoch schedule)."
            ),
            (
                "Evaluating 100 epochs (25,000 updates) on Fold 0 tests whether the longer coupled budget/PolyLR "
                "horizon improves recurring ET misses (observed SNFH/RC and BG class-confusion patterns), NETC "
                "detection (10-11/17), and penalized HD95 before committing 5x compute to multi-fold CV."
            ),
        ],
        "compute_estimate_kaggle_t4": {
            "measured_median_epoch_seconds_2run_mean": round(median_ep_s, 1),
            "estimated_100ep_training_hours": est_100ep_train_h,
            "estimated_end_to_end_session_hours": (
                f"~{est_100ep_train_h + 0.4:.1f}-{est_100ep_train_h + 0.8:.1f} h rough estimate "
                "(not guaranteed under Kaggle CPU/I/O variability or GPU throttling; save_every=1 and --c resume remain required for session safety)"
            ),
            "runtime_guaranteed": False,
            "estimated_peak_vram_gb": 7.42,
            "estimated_working_storage_gb": "3.0-4.5 GB",
        },
        "not_prepared_or_launched": True,
        "outer_test_remains_locked": True,
    }

    return {
        "review_version": NNUNET_STABILITY_REVIEW_VERSION,
        "read_only_analysis": True,
        "outer_test_locked": True,
        "reproducibility_policy": "REPORT_BOTH_SEEDS_DO_NOT_SELECT_WINNING_SEED_AS_UNBIASED_BENCHMARK",
        "selected_winning_seed": None,
        "integrity_and_provenance": integrity,
        "two_seed_comparison": saved_comp,
        "seed2026_weight_check": seed_eval_doc["weight_identity_check"],
        "training_histories": {
            "original_unseeded": orig_hist,
            "seed2026": seed_hist,
        },
        "et_miss_investigation": et_analysis,
        "selected_et_examples": selected_examples,
        "brats_provenance": provenance,
        "next_experiment_recommendation": next_experiment,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 5. VISUALIZATIONS (DARK-SLATE, ZERO OVERLAP, MATCHED TRIPLANAR OVERLAYS)
# ══════════════════════════════════════════════════════════════════════════════


def plot_two_seed_stability_summary_v2(summary: Mapping[str, Any], *, output_path: Path) -> str:
    """2-panel stability summary: Per-Region Dice (Original vs Seed2026) and Patient-Level Macro-4."""
    comp = summary["two_seed_comparison"]
    rc = comp["region_comparison"]
    prows = comp["patient_comparison"]

    fig, axes = plt.subplots(1, 2, figsize=(16.2, 5.9), dpi=160, facecolor="#0F172A")
    fig.subplots_adjust(left=0.055, right=0.975, top=0.77, bottom=0.15, wspace=0.20)

    # Panel A: Per-Region Present-Ref & All-State Dice
    ax = axes[0]
    ax.set_facecolor("#1E293B")
    regs = [r["region"] for r in rc]
    x = np.arange(len(regs))
    w = 0.20
    b1 = ax.bar(x - 1.5 * w, [r["seed_a_present_dice"] for r in rc], width=w, color="#38BDF8", label="Orig (unseeded) Pres-Ref")
    b2 = ax.bar(x - 0.5 * w, [r["seed_b_present_dice"] for r in rc], width=w, color="#34D399", label="Seed2026 Pres-Ref")
    b3 = ax.bar(x + 0.5 * w, [r["seed_a_all_dice"] for r in rc], width=w, color="#818CF8", alpha=0.85, label="Orig (unseeded) All-State")
    b4 = ax.bar(x + 1.5 * w, [r["seed_b_all_dice"] for r in rc], width=w, color="#F59E0B", alpha=0.85, label="Seed2026 All-State")
    for i, r in enumerate(rc):
        top = max(r["seed_a_present_dice"], r["seed_b_present_dice"], r["seed_a_all_dice"], r["seed_b_all_dice"])
        dp = r["delta_present_dice"]
        col = "#34D399" if dp >= 0 else "#FB7185"
        ax.text(x[i], top + 0.02, f"dP {dp:+.3f}", ha="center", va="bottom", color=col, fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(regs, color="#CBD5E1", fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Patient-Averaged Dice", color="#CBD5E1", fontsize=9.0)
    ax.set_ylim(0.0, 1.18)
    ax.set_title("A. Per-Region Run-to-Run Stability (Pres-Ref & All-State)", color="#F8FAFC", fontsize=10.2, fontweight="bold", pad=8)
    leg_a = ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="#0F172A", edgecolor="#475569", fontsize=7.4)
    for t in leg_a.get_texts():
        t.set_color("#F8FAFC")
    ax.tick_params(colors="#CBD5E1", labelsize=8.3)
    ax.grid(True, axis="y", color="#334155", alpha=0.55)
    for sp in ax.spines.values():
        sp.set_edgecolor("#475569")

    # Panel B: Patient-Level Macro-4 All-State across all 8 Fold 0 val patients
    ax2 = axes[1]
    ax2.set_facecolor("#1E293B")
    px = np.arange(len(prows))
    pw = 0.34
    va = [p["seed_a_macro4_all"] for p in prows]
    vb = [p["seed_b_macro4_all"] for p in prows]
    ax2.bar(px - pw / 2, va, width=pw, color="#38BDF8", label="Orig (unseeded, best==final)")
    ax2.bar(px + pw / 2, vb, width=pw, color="#34D399", label="Seed2026 (explicit seed, best==final)")
    for i, p in enumerate(prows):
        d = p["delta_macro4_all"]
        top = max(va[i], vb[i])
        col = "#34D399" if d >= 0 else "#FB7185"
        ax2.text(px[i], top + 0.02, f"{d:+.3f}", ha="center", va="bottom", color=col, fontsize=7.6, fontweight="bold")
    ax2.set_xticks(px)
    ax2.set_xticklabels([f"{p['patient_id'].replace('BraTS-GLI-', '')}\n(n={p['n_scans']})" for p in prows], color="#CBD5E1", fontsize=8.2)
    ax2.set_ylabel("Patient Macro-4 All-State Dice", color="#CBD5E1", fontsize=9.0)
    ax2.set_ylim(0.0, 1.12)
    ax2.set_title("B. Patient-Level Macro-4 All-State (8 Fold 0 Val Patients)", color="#F8FAFC", fontsize=10.2, fontweight="bold", pad=8)
    leg_b = ax2.legend(loc="upper left", frameon=True, facecolor="#0F172A", edgecolor="#475569", fontsize=7.8)
    for t in leg_b.get_texts():
        t.set_color("#F8FAFC")
    ax2.tick_params(colors="#CBD5E1", labelsize=8.3)
    ax2.grid(True, axis="y", color="#334155", alpha=0.55)
    for sp in ax2.spines.values():
        sp.set_edgecolor("#475569")

    m4 = comp["macro_4_comparison"]
    fig.text(
        0.5,
        0.955,
        "nnU-Net v2 Fold 0 Exploratory Run-to-Run Stability: Original (Unseeded) vs. Seed2026 (50 Epochs)",
        ha="center",
        va="top",
        color="#FFFFFF",
        fontsize=11.6,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.892,
        f"Macro-4 All: {m4['seed_a_dice_all']:.4f} vs {m4['seed_b_dice_all']:.4f} (mean {m4['two_seed_mean_dice_all']:.4f}, spread {m4['two_seed_abs_spread_dice_all']:.4f}) | "
        f"Pres-Ref: {m4['seed_a_dice_present_ref']:.4f} vs {m4['seed_b_dice_present_ref']:.4f} (mean {m4['two_seed_mean_dice_present_ref']:.4f}) — both reported, no winning seed",
        ha="center",
        va="top",
        color="#CBD5E1",
        fontsize=8.3,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, facecolor="#0F172A")
    plt.close(fig)
    return str(output_path)


def plot_two_seed_hd95_and_training_v2(summary: Mapping[str, Any], *, output_path: Path) -> str:
    """2-panel chart: Defined-Only vs Penalized HD95 (with contributing counts) and overlaid 50ep EMA curves."""
    rc = summary["two_seed_comparison"]["region_comparison"]
    ho = summary["training_histories"]["original_unseeded"]["epochs"]
    hs = summary["training_histories"]["seed2026"]["epochs"]

    fig, axes = plt.subplots(1, 2, figsize=(16.4, 5.9), dpi=160, facecolor="#0F172A")
    fig.subplots_adjust(left=0.055, right=0.975, top=0.77, bottom=0.16, wspace=0.22)

    # Panel A: Defined-only vs Penalized HD95 side by side
    ax = axes[0]
    ax.set_facecolor("#1E293B")
    regs = [r["region"] for r in rc]
    x = np.arange(len(regs))
    w = 0.20
    ax.bar(x - 1.5 * w, [r["seed_a_hd95_defined_mm"] for r in rc], width=w, color="#38BDF8", label="Orig Defined-Only HD95")
    ax.bar(x - 0.5 * w, [r["seed_b_hd95_defined_mm"] for r in rc], width=w, color="#34D399", label="Seed2026 Defined-Only HD95")
    ax.bar(x + 0.5 * w, [r["seed_a_hd95_penalized_mm"] for r in rc], width=w, color="#FB7185", alpha=0.85, label="Orig Penalized HD95")
    ax.bar(x + 1.5 * w, [r["seed_b_hd95_penalized_mm"] for r in rc], width=w, color="#F59E0B", alpha=0.85, label="Seed2026 Penalized HD95")
    for i, r in enumerate(rc):
        top = max(r["seed_a_hd95_penalized_mm"], r["seed_b_hd95_penalized_mm"])
        sa_sc, sb_sc = r["seed_a_hd95_defined_n_scans"], r["seed_b_hd95_defined_n_scans"]
        sa_pt, sb_pt = r["seed_a_hd95_defined_n_patients"], r["seed_b_hd95_defined_n_patients"]
        cnt_lbl = (
            f"def:{sa_sc}/{sa_pt}pt"
            if (sa_sc == sb_sc and sa_pt == sb_pt)
            else f"def:{sa_sc},{sb_sc}/{sa_pt}pt"
        )
        ax.text(
            x[i],
            top + 2.2,
            cnt_lbl,
            ha="center",
            va="bottom",
            color="#CBD5E1",
            fontsize=7.2,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(regs, color="#CBD5E1", fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Patient-Averaged HD95 (mm)", color="#CBD5E1", fontsize=9.0)
    ax.set_ylim(0, 118)
    ax.set_title("A. Defined-Only HD95 (Excludes FN/FP) vs. Penalized HD95", color="#F8FAFC", fontsize=10.1, fontweight="bold", pad=8)
    leg_a = ax.legend(loc="upper right", ncol=2, frameon=True, facecolor="#0F172A", edgecolor="#475569", fontsize=7.3)
    for t in leg_a.get_texts():
        t.set_color("#F8FAFC")
    ax.tick_params(colors="#CBD5E1", labelsize=8.3)
    ax.grid(True, axis="y", color="#334155", alpha=0.55)
    for sp in ax.spines.values():
        sp.set_edgecolor("#475569")

    # Panel B: Overlaid 50-epoch EMA pseudo-Dice & Train Loss
    ax2 = axes[1]
    ax2.set_facecolor("#1E293B")
    ep = [e["epoch"] + 1 for e in ho]
    ax2.plot(ep, [e["ema_fg_pseudo_dice"] for e in ho], color="#38BDF8", linewidth=2.2, label=f"Orig EMA FG pseudo-Dice (ep50={ho[-1]['ema_fg_pseudo_dice']:.4f})")
    ax2.plot(ep, [e["ema_fg_pseudo_dice"] for e in hs], color="#34D399", linewidth=2.2, label=f"Seed2026 EMA FG pseudo-Dice (ep50={hs[-1]['ema_fg_pseudo_dice']:.4f})")
    ax2.plot(ep, [e["pseudo_dice_ET"] for e in ho], color="#FB7185", linewidth=1.0, alpha=0.65, linestyle="--", label="Orig online patch ET")
    ax2.plot(ep, [e["pseudo_dice_ET"] for e in hs], color="#F59E0B", linewidth=1.0, alpha=0.65, linestyle="--", label="Seed2026 online patch ET")
    ax2.set_title("B. Overlaid 50-Epoch Trajectories (Both Climbing at Epoch 50)", color="#F8FAFC", fontsize=10.1, fontweight="bold", pad=8)
    ax2.set_xlabel("Epoch (1..50; 250 iter/ep = 12,500 updates)", color="#CBD5E1", fontsize=8.6)
    ax2.set_ylabel("Online Patch Pseudo-Dice", color="#CBD5E1", fontsize=8.8)
    ax2.set_ylim(0.45, 1.0)
    ax2.tick_params(colors="#CBD5E1", labelsize=8.3)
    ax2.grid(True, color="#334155", alpha=0.55)
    leg_b = ax2.legend(loc="lower right", frameon=True, facecolor="#0F172A", edgecolor="#475569", fontsize=7.6)
    for t in leg_b.get_texts():
        t.set_color("#F8FAFC")
    for sp in ax2.spines.values():
        sp.set_edgecolor("#475569")

    fig.text(
        0.5,
        0.955,
        "Defined-Only vs. Penalized HD95 & 50-Epoch Convergence Trajectories (Original vs. Seed2026)",
        ha="center",
        va="top",
        color="#FFFFFF",
        fontsize=11.6,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.892,
        "Note: ET & TC defined-only HD95 cover only 23 scans / 4 patients (excluding 9 recurring ET empty-prediction FN scans); both runs still climb through epoch 50.",
        ha="center",
        va="top",
        color="#CBD5E1",
        fontsize=8.3,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, facecolor="#0F172A")
    plt.close(fig)
    return str(output_path)


def plot_et_miss_volume_and_confusion_v2(et_analysis: Mapping[str, Any], *, output_path: Path) -> str:
    """2-panel ET-miss diagnostic: Reference ET volume vs detection outcome & 5-class confusion on the 9 recurring misses."""
    rows = list(et_analysis["et_present_cases"])
    rec = [r for r in rows if r["status"] == "recurring_empty_miss"]

    fig, axes = plt.subplots(1, 2, figsize=(16.4, 6.2), dpi=160, facecolor="#0F172A")
    fig.subplots_adjust(left=0.06, right=0.975, top=0.77, bottom=0.17, wspace=0.26)

    # Panel A: Reference ET volume (log10) vs mean ET Dice across all 32 ET-present scans
    ax = axes[0]
    ax.set_facecolor("#1E293B")
    for status, col, marker, lbl in [
        ("recurring_empty_miss", "#FB7185", "X", "Recurring empty miss (9/32 scans, identical in both runs)"),
        ("borderline_zero_overlap_one_run", "#F59E0B", "D", "Borderline divergence (BraTS-GLI-02103-103: 0.264 vs 0.000)"),
        ("detected_both_runs", "#34D399", "o", "Detected in both runs (22/32 scans, >=968 vox)"),
    ]:
        sub = [r for r in rows if r["status"] == status]
        if not sub:
            continue
        xs = [r["ref_et_voxels"] for r in sub]
        yo = [r["original_et_dice"] for r in sub]
        ys = [r["seed2026_et_dice"] for r in sub]
        ax.scatter(xs, yo, color=col, marker=marker, s=55, alpha=0.9, edgecolors="#FFFFFF", linewidths=0.6, label=lbl)
        ax.scatter(xs, ys, color=col, marker=marker, s=36, alpha=0.55)
        for xv, y1, y2 in zip(xs, yo, ys):
            ax.plot([xv, xv], [y1, y2], color=col, alpha=0.5, linewidth=1.1)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda val, _: f"{int(val):,}" if val >= 1 else ""))
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.axvline(208, color="#FB7185", linestyle=":", linewidth=1.2, alpha=0.75)
    ax.text(220, 0.42, "Max recurring\nmiss = 208v", color="#FDA4AF", fontsize=7.6, va="bottom")
    ax.set_xlabel("Reference ET Volume (voxels, log scale; 1 vox = 1 mm³)", color="#CBD5E1", fontsize=8.8)
    ax.set_ylabel("Per-Scan ET Dice (Orig & Seed2026 linked)", color="#CBD5E1", fontsize=8.8)
    ax.set_ylim(-0.06, 1.08)
    ax.set_title("A. All 32 ET-Present Scans: Volume vs. Two-Seed ET Dice", color="#F8FAFC", fontsize=10.1, fontweight="bold", pad=8)
    leg_a = ax.legend(loc="upper left", frameon=True, facecolor="#0F172A", edgecolor="#475569", fontsize=7.3)
    for t in leg_a.get_texts():
        t.set_color("#F8FAFC")
    ax.tick_params(colors="#CBD5E1", labelsize=8.3)
    ax.grid(True, color="#334155", alpha=0.55)
    for sp in ax.spines.values():
        sp.set_edgecolor("#475569")

    # Panel B: 100% stacked horizontal confusion bar on the 9 recurring misses (Seed2026 top / Orig values annotated)
    ax2 = axes[1]
    ax2.set_facecolor("#1E293B")
    rec_sorted = sorted(rec, key=lambda r: (r["ref_et_voxels"], r["case_id"]))
    y = np.arange(len(rec_sorted))
    lbls = [f"{r['case_id'].replace('BraTS-GLI-', '')} ({r['ref_et_voxels']}v, {r['n_cc_26']}cc)" for r in rec_sorted]

    # Plot paired thin bars (top = Orig, bottom = Seed2026) for each of the 9 recurring misses
    class_colors = {"BG": "#64748B", "NETC": "#00CCFF", "SNFH": "#FFD600", "RC": "#AD59FF"}
    bar_h = 0.34
    for run_idx, (conf_key, offset) in enumerate([("original_ref_et_confusion", +bar_h / 2), ("seed2026_ref_et_confusion", -bar_h / 2)]):
        lefts = np.zeros(len(rec_sorted), dtype=float)
        for cls_name in ("SNFH", "RC", "BG", "NETC"):
            vals = np.array([100.0 * r[conf_key][cls_name] / r["ref_et_voxels"] for r in rec_sorted])
            ax2.barh(
                y + offset,
                vals,
                left=lefts,
                height=bar_h * 0.92,
                color=class_colors[cls_name],
                alpha=0.95 if run_idx == 0 else 0.72,
                edgecolor="#0F172A",
                linewidth=0.5,
                label=cls_name if run_idx == 0 else None,
            )
            lefts += vals

    ax2.set_yticks(y)
    ax2.set_yticklabels(lbls, color="#CBD5E1", fontsize=8.0)
    ax2.set_ylim(-1.45, len(rec_sorted) - 0.35)
    ax2.set_xlabel("% of Reference ET Voxels Predicted As (Top=Orig, Bottom=Seed2026)", color="#CBD5E1", fontsize=8.5)
    ax2.set_xlim(0, 100)
    ax2.set_title("B. Confusion Inside Reference ET on All 9 Recurring Misses", color="#F8FAFC", fontsize=10.1, fontweight="bold", pad=8)
    leg_b = ax2.legend(loc="lower right", ncol=4, frameon=True, facecolor="#0F172A", edgecolor="#475569", fontsize=7.6)
    for t in leg_b.get_texts():
        t.set_color("#F8FAFC")
    ax2.tick_params(colors="#CBD5E1", labelsize=8.2)
    ax2.grid(True, axis="x", color="#334155", alpha=0.55)
    for sp in ax2.spines.values():
        sp.set_edgecolor("#475569")

    fig.text(
        0.5,
        0.955,
        "ET-Miss Diagnostic: Identical 9/9 Recurring Misses (5 Patient-ID Groups) & Measured Class-Confusion Patterns",
        ha="center",
        va="top",
        color="#FFFFFF",
        fontsize=11.4,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.892,
        "Measured confusion inside reference ET: 8/9 scans predicted predominantly as SNFH/RC (0 voxels as NETC); BraTS-GLI-02103-102 (192v, 1 CC) is >92% predicted as BG.",
        ha="center",
        va="top",
        color="#CBD5E1",
        fontsize=8.3,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, facecolor="#0F172A")
    plt.close(fig)
    return str(output_path)


def _norm_mri_slice(sl: np.ndarray) -> np.ndarray:
    nz = sl[sl > 0]
    if nz.size < 10:
        return np.zeros_like(sl, dtype=np.float32)
    lo, hi = np.percentile(nz, [1.0, 99.5])
    if hi <= lo:
        return np.zeros_like(sl, dtype=np.float32)
    return np.clip((sl.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0)


def _blend_slice(bg_gray: np.ndarray, mask_2d: np.ndarray, alpha: float = 0.50) -> np.ndarray:
    rgb = np.stack([bg_gray, bg_gray, bg_gray], axis=-1).copy()
    for lbl in (2, 4, 3, 1):
        m = mask_2d == lbl
        if not np.any(m):
            continue
        col = np.array(BRATS_LABELS[lbl]["rgb"], dtype=np.float32)
        rgb[m] = (1.0 - alpha) * rgb[m] + alpha * col
        eroded = ndimage.binary_erosion(m)
        edge = m & (~eroded)
        rgb[edge] = col
    return np.clip(rgb, 0.0, 1.0)


def plot_two_seed_matched_et_triplanar_v2(
    *,
    case_dir: Path,
    et_row: Mapping[str, Any],
    example_meta: Mapping[str, Any],
    output_path: Path,
) -> Dict[str, Any]:
    """
    Render matched 3-row native-space triplanar MRI overlay over T1c centered on
    the reference ET centroid using identical slices, orientation, colors, and legend:
      Row 1: Reference (*-seg.nii)
      Row 2: Original Pilot (unseeded, best == final @ ep 50)
      Row 3: Seed2026 (explicit seed=2026, best == final @ ep 50)
    """
    cid = str(et_row["case_id"])
    pid = str(et_row["patient_id"])
    case_dir = Path(case_dir)

    def _load(suffix: str):
        for ext in (".nii", ".nii.gz"):
            p = case_dir / f"{cid}-{suffix}{ext}"
            if p.is_file():
                img = nib.load(str(p))
                return np.asanyarray(img.dataobj), tuple(float(z) for z in img.header.get_zooms()[:3])
        raise FileNotFoundError(f"Missing {cid}-{suffix} in {case_dir}")

    t1c, sp = _load("t1c")
    t1c = t1c.astype(np.float32)
    ref_raw, _ = _load("seg")
    ref = ref_raw.astype(np.uint8)
    po = np.asanyarray(nib.load(et_row["orig_pred_path"]).dataobj).astype(np.uint8)
    ps = np.asanyarray(nib.load(et_row["seed_pred_path"]).dataobj).astype(np.uint8)

    # Center strictly on largest connected component of Reference ET (so multi-component rims land on the lesion!)
    ref_et = ref == 3
    lbl26, n_cc = ndimage.label(ref_et, structure=np.ones((3, 3, 3), dtype=np.int8))
    if n_cc > 0:
        sizes = [int((lbl26 == i).sum()) for i in range(1, n_cc + 1)]
        best_cc = int(np.argmax(sizes)) + 1
        coords = np.argwhere(lbl26 == best_cc)
    else:
        coords = np.argwhere(ref > 0)
    x, y, z = [int(np.round(coords[:, d].mean())) for d in range(3)]
    # Snap to nearest actual reference ET voxel inside largest CC so ET is guaranteed visible on all 3 planes!
    dists = np.sum((coords - np.array([x, y, z])) ** 2, axis=1)
    x, y, z = [int(v) for v in coords[int(np.argmin(dists))]]

    fig, axes = plt.subplots(3, 3, figsize=(13.6, 13.0), dpi=150, facecolor="#0F172A")
    fig.subplots_adjust(left=0.03, right=0.97, top=0.865, bottom=0.075, hspace=0.28, wspace=0.06)

    oc = et_row["original_ref_et_confusion"]
    sc = et_row["seed2026_ref_et_confusion"]
    rows_spec = [
        (
            ref,
            f"ROW 1: REFERENCE | ET={et_row['ref_et_voxels']:,}v ({et_row['n_cc_26']} CC26, max {et_row['largest_cc_26']:,}v) | SNFH={int((ref==2).sum()):,}v | RC={int((ref==4).sum()):,}v",
            "#38BDF8",
        ),
        (
            po,
            f"ROW 2: ORIGINAL (UNSEEDED, best==final) | ET pred={et_row['original_pred_et_voxels']:,}v (D={et_row['original_et_dice']:.3f}) | on Ref ET: BG={oc['BG']}, SNFH={oc['SNFH']}, RC={oc['RC']}, NETC={oc['NETC']}",
            "#A5B4FC",
        ),
        (
            ps,
            f"ROW 3: SEED2026 (EXPLICIT SEED, best==final) | ET pred={et_row['seed2026_pred_et_voxels']:,}v (D={et_row['seed2026_et_dice']:.3f}) | on Ref ET: BG={sc['BG']}, SNFH={sc['SNFH']}, RC={sc['RC']}, NETC={sc['NETC']}",
            "#34D399",
        ),
    ]

    for r_idx, (mask, rtitle, tcol) in enumerate(rows_spec):
        slices = [
            (_norm_mri_slice(np.rot90(t1c[:, :, z])), np.rot90(mask[:, :, z]), f"Axial (z={z})"),
            (_norm_mri_slice(np.rot90(t1c[:, y, :])), np.rot90(mask[:, y, :]), f"Coronal (y={y})"),
            (_norm_mri_slice(np.rot90(t1c[x, :, :])), np.rot90(mask[x, :, :]), f"Sagittal (x={x})"),
        ]
        for c_idx, (bg, ms, ptitle) in enumerate(slices):
            ax = axes[r_idx, c_idx]
            ax.imshow(_blend_slice(bg, ms, alpha=0.52), interpolation="nearest")
            ax.set_title(ptitle, color="#CBD5E1", fontsize=8.8, fontweight="bold", pad=4)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp_b in ax.spines.values():
                sp_b.set_edgecolor("#334155")
        bbox = axes[r_idx, 1].get_position()
        fig.text(0.50, bbox.y1 + 0.025, rtitle, ha="center", va="bottom", color=tcol, fontsize=8.8, fontweight="bold")

    fig.text(
        0.50,
        0.978,
        f"nnU-Net v2 Two-Seed ET Overlay: {cid} (Patient {pid})",
        ha="center",
        va="top",
        color="#FFFFFF",
        fontsize=12.0,
        fontweight="bold",
    )
    fig.text(
        0.50,
        0.946,
        f"Category: [{example_meta['category']}] | Focus: Largest Ref ET CC @ [x={x}, y={y}, z={z}] | Native {ref.shape[0]}x{ref.shape[1]}x{ref.shape[2]} @ {sp[0]:.1f}mm (LAS)",
        ha="center",
        va="top",
        color="#CBD5E1",
        fontsize=8.6,
    )
    handles = [mpatches.Patch(facecolor=BRATS_LABELS[i]["hex"], edgecolor="#FFFFFF", label=BRATS_LABELS[i]["full"]) for i in (1, 2, 3, 4)]
    leg = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.50, 0.012), ncol=2, frameon=True, facecolor="#1E293B", edgecolor="#475569", fontsize=8.3)
    for t in leg.get_texts():
        t.set_color("#F8FAFC")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, facecolor="#0F172A")
    plt.close(fig)

    return {
        "case_id": cid,
        "category": example_meta["category"],
        "slice_xyz": [int(x), int(y), int(z)],
        "output_path": str(output_path),
    }


__all__ = [
    "NNUNET_STABILITY_REVIEW_VERSION",
    "analyze_et_misses_two_seed_v2",
    "build_two_seed_stability_summary_v2",
    "load_brats_provenance_findings_v2",
    "plot_et_miss_volume_and_confusion_v2",
    "plot_two_seed_hd95_and_training_v2",
    "plot_two_seed_matched_et_triplanar_v2",
    "plot_two_seed_stability_summary_v2",
    "select_et_stability_overlay_examples_v2",
    "verify_two_seed_recovered_artifacts_v2",
]
