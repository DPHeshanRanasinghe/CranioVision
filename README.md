<div align="center">

# CranioVision

**Multimodal 3D Post-Treatment Glioma MRI Segmentation & Research Workstation**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MONAI 1.5.2](https://img.shields.io/badge/MONAI-1.5.2-00A98F)](https://monai.io/)
[![Next.js 14](https://img.shields.io/badge/Next.js-14-000000?logo=nextdotjs&logoColor=white)](https://nextjs.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-2563EB)](LICENSE)
[![Status: Ongoing Research](https://img.shields.io/badge/Status-Ongoing%20Research-475569)](#milestones--roadmap)

[Workstation Demo](#workstation-walkthrough) · [Models & 5-Label Schema](#three-pipelines--5-label-schema) · [Fold 0 Results](#evaluation-scope--verified-results) · [Capabilities](#workstation-capabilities) · [Local Setup](#local-setup--artifacts) · [Licensing](#licensing--third-party-attribution)

</div>

> [!IMPORTANT]
> **Research Use Only:** CranioVision is an ongoing academic research prototype for multimodal 3D post-treatment glioma MRI segmentation, cross-model comparison, and anatomical visualization. It is **not clinically validated**, **not a medical device**, and **not cleared for clinical diagnosis, prognosis, or surgical planning**, and it makes **no claim of state-of-the-art performance**.

CranioVision v2.2 pairs three frozen Fold 0 development pipelines (**Attention U-Net M3E**, **nnU-Net v2 50-epoch pilot**, and **scratch SwinUNETR**) under the corrected BraTS-GLI 2024 five-label post-treatment schema with a local Next.js + FastAPI research workstation. On a single co-registered four-modality MRI case (`T1n`, `T1c`, `T2w`, `T2-FLAIR`), researchers can inspect synchronized 3D and 2D native-space segmentations, cross-model disagreements, opt-in experimental 2D/3D scalar Grad-CAM heatmaps, QC-gated standard-brain (`MNI152NLin6Asym`) views with exploratory Harvard–Oxford (`thr25`) atlas context, native NIfTI mask exports, and unified read-only 3-model Case Comparison PDF reports.

<p align="center">
  <img src="assets/workstation-hero.png" alt="CranioVision v2.2 Radiology Research Workstation displaying patient-native 3D five-label glioma segmentation from nnU-Net v2 on Fold 0 inner-validation scan BraTS-GLI-02194-103, alongside compartment volumes in mL and derived tumor core measurements." width="100%" />
</p>
<p align="center">
  <em>Patient-native 3D workstation view (<code>nnU-Net v2</code>, Fold 0 inner-validation scan <code>BraTS-GLI-02194-103</code>) showing the four non-overlapping foreground compartments (ET, NETC, SNFH, RC), authoritative native volumes (mL), and derived regions strictly excluding the resection cavity.</em>
</p>

---

## Workstation Walkthrough

The silent walkthrough below cycles through eight live workstation states captured on Fold 0 inner-validation scan `BraTS-GLI-02194-103`: (1) Patient-Native 3D (`nnU-Net v2`), (2) Native T1c MRI Slice 5-Label Overlay (`Axial 99/182`), (3) Cross-Model Disagreement (`Model Differences`), (4) Experimental 3D Grad-CAM Isosurfaces (`Attention U-Net` `ET`, `model.1.merge`), (5) Experimental Peak-Slice 2D Grad-CAM (`Axial 74/182`), (6) QC-Verified Standard-Brain 3D View (`MNI152NLin6Asym`), (7) Exploratory Harvard–Oxford (`thr25`) Atlas Context & QC Card, and (8) Unified 3-Model Case Comparison PDF Preview (`Complete 3/3`).

<p align="center">
  <img src="assets/workstation-demo.gif" alt="Animated eight-step walkthrough of the CranioVision v2.2 workstation on BraTS-GLI-02194-103 covering patient-native 3D segmentation, 2D MRI slice overlay, cross-model disagreement slices, experimental 3D and 2D Grad-CAM for Attention U-Net ET, MNI152NLin6Asym standard-brain 3D view, QC-gated exploratory Harvard-Oxford atlas context, and the unified 3-model Case Comparison PDF preview." width="100%" />
</p>

### Visual Highlights

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/workstation-gradcam-3d.png" alt="Experimental patient-native 3D Grad-CAM scalar isosurfaces for Attention U-Net enhancing tissue (ET) from layer model.1.merge overlaid on a dimmed segmentation backdrop on BraTS-GLI-02194-103." width="100%" />
      <p><strong>Experimental 3D Scalar Grad-CAM (Patient Native)</strong> — Multi-level Marching Cubes isosurfaces computed directly from saved native-space float32 positive attribution maps (<code>Attention U-Net</code>, <code>ET</code>, <code>model.1.merge</code>) with interactive threshold, dimmed segmentation backdrop, and peak-slice navigation. <em>Experimental interpretability aid only; not validated as clinical evidence.</em></p>
    </td>
    <td width="50%" valign="top">
      <img src="assets/workstation-atlas-qc.png" alt="Exploratory Standard-Brain Atlas Context panel showing passed MNI152NLin6Asym ANTs SyN registration QC metrics and top Harvard-Oxford thr25 cortical and subcortical regions alongside authoritative native compartment volumes in mL." width="100%" />
      <p><strong>QC-Gated Exploratory Atlas Context (<code>MNI152NLin6Asym</code>)</strong> — Per-case independent registration QC metrics (whole-brain Dice, healthy Dice, healthy NCC, centroid shift, L/R agreement, non-positive <code>det(J)</code>) gating inverse-projected Harvard–Oxford (<code>maxprob-thr25-1mm</code>) region context while keeping volumes strictly in native MRI space. <em>Exploratory anatomical context only; not functional localization or surgical risk estimation.</em></p>
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <img src="assets/workstation-case-pdf.png" alt="In-browser PDF.js preview modal displaying Page 1 of 4 of the CranioVision Comprehensive 3-Model Case Comparison Report with Complete 3/3 badge, checkpoint SHA-256 summary, and matched-slice visual overlays across Native T1c, Attention U-Net M3E, nnU-Net v2, and SwinUNETR." width="82%" />
      <p><strong>Unified 3-Model Case Comparison PDF (In-Browser Preview)</strong> — Read-only 4-page research report summarizing all three models in fixed order with explicit <code>Complete (3/3)</code> vs. <code>Partial (N/3)</code> badges, SHA-256 digests, matched-slice overlays, native volumes (<code>mL</code>), reference Dice/HD95 (<code>mm</code>), cross-model agreement, and already-computed experimental Grad-CAM or QC-verified atlas context.</p>
    </td>
  </tr>
</table>

---

## Three Pipelines & 5-Label Schema

### Model Pipelines

| Pipeline | Frozen Fold 0 Checkpoint | Framework / Pin | Grad-CAM Target Layer | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Attention U-Net (M3E)** | Best epoch 17 / 2,006 updates (stopped epoch 27) | PyTorch + custom 3D Attention U-Net (`InstanceNorm`, NETC-weighted CE) | `model.1.merge` (opt-in 2D & patient 3D) | Selected from Milestone 3E normalization & class-weighting ablations |
| **nnU-Net v2 (50-ep Pilot)** | Epoch 50 / 12,500 updates (best & final weights bit-identical) | `nnunetv2==2.6.4` (`3d_fullres` custom save-every-epoch trainer) | `decoder.stages.4` (opt-in 2D & patient 3D; single unflipped view) | Reduced-budget 50-epoch pilot (not the standard 1,000-epoch recipe); 8-view mirror TTA for segmentation |
| **SwinUNETR (Scratch)** | Best epoch 28 / 3,304 updates (stopped epoch 38) | `monai==1.5.2` (`SwinUNETR`, `feature_size=48`) | Withheld (`NO-GO` under predeclared C8 CPU runtime criteria) | Trained from scratch; ordinary single-view inference retained over mirror TTA and CT SSL init |

### Corrected BraTS-GLI 2024 Five-Label Schema

All pipelines take four co-registered, skull-stripped 3D MRI sequences (`T1n`, `T1c`, `T2w`, `T2-FLAIR`) and output discrete native-space integer masks in `{0, 1, 2, 3, 4}`:

| Raw Label | Code | Compartment | Included in `TC` | Included in `WT` |
| :---: | :---: | :--- | :---: | :---: |
| `0` | `BG` | Background | — | — |
| `1` | `NETC` | Non-enhancing tumor core | Yes | Yes |
| `2` | `SNFH` | Surrounding non-enhancing FLAIR hyperintensity | No | Yes |
| `3` | `ET` | Enhancing tissue | Yes | Yes |
| `4` | `RC` | Resection cavity | **No (excluded)** | **No (excluded)** |

- **Derived composite regions:** `TC = NETC + ET ({1, 3})` and `WT = NETC + SNFH + ET ({1, 2, 3})`. Both **strictly exclude `RC ({4})`**.
- Legacy 4-class mappings and historical pre-audit results (such as `0.7929` Dice on 30 cases or legacy weighted ensembles) are superseded and must not be cited as results of this corrected pipeline.

---

## Evaluation Scope & Verified Results

### Cohort & Patient-Grouped Split

Evaluations use a fixed **200-scan / 39-base-ID-group** BraTS 2024-derived post-treatment glioma subset conservatively grouped by base ID to prevent known same-group split leakage ([brats_gli_2024_5fold_patient_grouped_v1.json](data/splits/brats_gli_2024_5fold_patient_grouped_v1.json)):

| Fold 0 Partition | Scans | Base-ID Groups | Status |
| :--- | ---: | ---: | :--- |
| Training | 118 | 23 | Used for Fold 0 training |
| Inner validation | 41 | 8 | Development & model-selection holdout (results below) |
| Outer test | 41 | 8 | **Strictly locked** (never accessed during development) |
| **Total** | **200** | **39** | Fixed five-fold grouped manifest |

> **Dataset Provenance Distinction:** All **200/200 case IDs** match unique training rows in the official BraTS supplementary metadata. However, the subset was obtained via a Kaggle mirror, so byte-for-byte MRI/mask content equivalence to the corrected official BraTS 2024 v2 archive remains unverified, and base-ID grouping serves as a conservative leakage safeguard rather than an independently established patient-identity mapping.

### Fold 0 Inner-Validation Development Results

The primary metric is **patient-averaged Macro-4 All-State Dice**: compute Dice over `{ET, TC, WT, RC}` per scan, average scans within each base-ID group, then weight all 8 groups equally (`NETC` and `SNFH` are tracked separately). Under all-state scoring, both-empty reference/prediction regions receive `1.0`, while an empty reference with any non-empty prediction receives `0.0`—making even small false-positive regions materially penalizing.

All scores below are **Fold 0 inner-validation development results** (41 scans / 8 base-ID groups) that informed experiment selection. They are **not** independent outer-test scores or a multi-fold benchmark.

| Pipeline / Experiment | Evaluated Checkpoint & Optimizer-Update Budget | Inner-Val Macro-4 All-State Dice |
| :--- | :--- | ---: |
| Attention U-Net — M3E (`InstanceNorm`, NETC-weighted CE) | Best epoch 17 / 2,006 updates; stopped epoch 27 | `0.6065` |
| SwinUNETR — trained from scratch, ordinary inference | Best epoch 28 / 3,304 updates; stopped epoch 38 | `0.6581` |
| **nnU-Net v2 — reduced-budget 50-epoch pilot** | **Epoch 50 / 12,500 updates; best & final weights identical** | **`0.7461`** |
| nnU-Net v2 — second run, explicit seed `2026` | Epoch 50 / 12,500 updates; best & final weights identical | `0.7433` |
| SwinUNETR — 8-view mirror TTA | Frozen epoch-28 scratch checkpoint; no retraining | `0.6451` |
| SwinUNETR — CT self-supervised encoder initialization | Best epoch 32 / 3,776 updates; stopped epoch 42 | `0.6455` |
| Five-label hard-mask majority ensemble (M3E + nnU-Net + SwinUNETR) | Voxel-wise majority vote, fixed `nnunet` 3-way tie-breaker — **UI Gate: FAIL (withheld)** | `0.7191` |

#### Methodological Caveats & Key Takeaways

- **Non-equivalent budgets and checkpoint selection:** Epochs are 1-indexed and not comparable across pipelines. Attention U-Net and SwinUNETR ran **118 updates/epoch** (batch size 1) with validation-selected early-stopped checkpoints, whereas nnU-Net v2 ran **250 updates/epoch** (batch size 2) for a fixed 50-epoch reduced-budget pilot (`12,500` updates) rather than its standard 1,000-epoch recipe. These results compare end-to-end pipelines, not controlled architecture-only ablations.
- **nnU-Net v2 stability:** The explicit seed-2026 run (`0.7433` vs. `0.7461`) provides a limited Fold 0 stability check, not multi-fold validation or a strictly seed-isolated comparison against the original unseeded run.
- **SwinUNETR ablations:** Eight-view mirror TTA reduced Macro-4 All-State Dice (`0.6581 → 0.6451`) while leaving Present-Reference Macro-4 Dice virtually unchanged (`0.7565 → 0.7563`) and worsening penalized HD95 (`56.32 → 60.82 mm`). CT SSL encoder transfer (`0.6455`) also trailed scratch training on the primary metric; scratch ordinary inference remains the reference.
- **Withheld 5-label hard-mask ensemble (`0.7191` — UI Gate FAIL):** Evaluated strictly on saved native masks under a unified `337.0 mm` HD95 penalty, hard-mask majority voting improved penalized Macro-4 HD95 (`49.20 mm` vs. `58.31 mm` for nnU-Net v2) but dropped Macro-4 All-State Dice by `-0.0270` (`0.7191` vs. `0.7461`) due to correlated empty-reference false positives from Attention U-Net and SwinUNETR. Because it failed predeclared UI gate thresholds, it is intentionally withheld from the workstation UI.

### Research Audit & Feasibility Reports

All protocols, reviews, and feasibility reports live under [research/](research/):

- **Training & baseline reviews:** [Attention U-Net M3E](research/audit/MILESTONE_3E_RESULTS_REVIEW.md) · [nnU-Net v2 Fold 0 Pilot](research/training/NNUNET_V2_FOLD0_PILOT_RESULTS_REVIEW.md) · [nnU-Net Seed-2026 Stability](research/training/NNUNET_V2_FOLD0_SEED2026_STABILITY_REVIEW.md) · [SwinUNETR Scratch Baseline](research/training/SWIN_UNETR_FOLD0_RESULTS_REVIEW.md) · [SwinUNETR Mirror TTA](research/training/SWIN_UNETR_FOLD0_MIRROR_TTA_RESULTS_REVIEW.md) · [SwinUNETR CT SSL Transfer](research/training/SWIN_UNETR_FOLD0_CT_SSL_INIT_RESULTS_REVIEW.md)
- **v2.2 feasibility & benchmark reports:** [5-Label Hard-Mask Ensemble Benchmark](research/training/ENSEMBLE_FOLD0_BENCHMARK.md) · [MNI152NLin6Asym Registration & Atlas Feasibility](research/training/ATLAS_REGISTRATION_FEASIBILITY.md) · [Grad-CAM Acceptance Criteria](research/training/GRADCAM_MULTIMODEL_ACCEPTANCE_CRITERIA.md) · [Attention U-Net Grad-CAM](research/training/GRADCAM_M3E_FEASIBILITY.md) · [nnU-Net Grad-CAM](research/training/GRADCAM_NNUNET_FEASIBILITY.md) · [SwinUNETR Grad-CAM](research/training/GRADCAM_SWIN_FEASIBILITY.md) · [Patient-Native 3D Scalar Grad-CAM](research/training/GRADCAM_3D_FEASIBILITY.md)
- **Dataset & legacy distinction audits:** [Dataset Audit Report](research/audit/DATASET_AUDIT_REPORT.md) · [Current Baseline & Legacy Distinction](research/audit/CURRENT_BASELINE_AND_LEGACY_DISTINCTION.md)

---

## Workstation Capabilities

- **Synchronized 3-Model Analysis:** Run a single model or compare all available frozen checkpoints on Fold 0 inner-validation demo scans or uploaded case folders (`-t1n`, `-t1c`, `-t2w`, `-t2f`, optional `-seg` for single-case reference Dice/HD95). Recognized locked Fold 0 outer-test group IDs are rejected by the upload route. Switching completed models updates the 3D/2D viewers, volume breakdown, metrics, atlas context, and NIfTI mask export together.
- **Native NIfTI Exports & Cross-Model Disagreement:** Download discrete 5-label `.nii.gz` masks preserving exact input affine and orientation, inspect whole-scan and foreground-union agreement metrics, and toggle **Model Differences** to visualize conflicting voxel labels across completed models on native MRI slices.
- **Unified 3-Model Case Comparison PDF (`GET /runs/{run_id}/report`):** Generates a structured 4-page research PDF with explicit **Complete (`3/3`)** or **Partial (`N/3`)** badges, zero cross-model substitution, matched-slice previews, authoritative native volumes (`mL`), reference Dice/HD95 (`mm`), cross-model agreement, already-computed experimental Grad-CAM, and optional QC-verified atlas context. Export is **strictly read-only** (never triggers inference, Grad-CAM, or registration). The workstation embeds an in-browser **PDF.js preview** with a **Retry PDF preview** recovery action and a **120-second proxy timeout** for busy CPU hosts.
- **Patient Native & QC-Gated Standard-Brain (`MNI152NLin6Asym`) Views:** Switch between authoritative **Patient Native** space and opt-in **Standard Brain (`MNI152NLin6Asym`, 1 mm `LAS`)** alignment computed via lesion/cavity-masked ANTs SyN (`syn_masked`). Every alignment must pass independent registration QC (`gate_version=2`: healthy-brain Dice `>= 0.90`, healthy NCC `>= 0.55`, centroid shift `<= 3.0 mm`, L/R agreement `>= 99.0%`, non-positive Jacobian `<= 0.5%`, min `det(J) >= 0.05`, finite metrics, valid warp, and exact 5-label preservation); failed QC automatically suppresses template views and atlas labels with explicit failure reasons.
  - *Registration & atlas limitations:* Exploratory **Harvard–Oxford (`maxprob-thr25-1mm`)** cortical/subcortical context is projected back into native space so compartment volumes (`mL`) always remain authoritative in native patient coordinates (nonlinear MNI scaling can distort large-lesion volumes by `+29%` to `+54%`). Local atlas boundary accuracy around postoperative cavities, edema, and mass effect has not been validated against independent anatomical landmarks; atlas summaries are **exploratory anatomical context only**, never functional localization or surgical risk estimates.
- **Gated Opt-In 2D & Patient-Native 3D Experimental Grad-CAM:** Available strictly for **Attention U-Net M3E** (`model.1.merge`) and **nnU-Net v2** (`decoder.stages.4`, single unflipped forward/backward pass vs. 8-view mirror-TTA segmentation). Renders positive class-specific attribution directly from saved native-space float32 heatmaps onto 2D MRI slices and 3D Marching Cubes scalar isosurfaces (with adjustable threshold, dimmed segmentation backdrop, and Jump-to-Peak-Slice navigation). Switching models clears active attribution immediately; SwinUNETR Grad-CAM (withheld per C8 CPU runtime criteria) and template-space Grad-CAM (deferred) are explicitly disabled.

---

## Local Setup & Artifacts

### Prerequisites

- **Python 3.11 or 3.12** (64-bit)
- **Node.js 20+** and `npm`
- Local copies of the frozen Fold 0 checkpoints and (optionally) BraTS-format NIfTI scans and FSL Harvard–Oxford atlas NIfTIs — **none of these binary data/weight/atlas files are distributed in this repository**

### 1. Install Dependencies

From the repository root (PowerShell shown; adjust activation path for bash/zsh):

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt -r backend/requirements.txt "monai==1.5.2" "nnunetv2==2.6.4" "numpy<2.4"
npm --prefix frontend ci
```

> For NVIDIA CUDA acceleration, install the PyTorch CUDA build matching your driver before or after the command above. The `nnU-Net v2` adapter installs its custom save-every-epoch trainer into the active Python environment, so the virtual environment must be writable.

### 2. Configure SHA-256-Verified Artifacts & Environment Variables

Before deserializing any model checkpoint, [backend/services/corrected_inference.py](backend/services/corrected_inference.py) verifies exact SHA-256 digests. Models whose environment variables are unset or missing simply appear as unavailable in the selector.

| Environment Variable | Required / Optional | Purpose |
| :--- | :---: | :--- |
| `CRANIOVISION_ATTENTION_CHECKPOINT` | Optional (per model) | Path to M3E `best.pt` (`sha256: 469023f6...58d600`) |
| `CRANIOVISION_NNUNET_FOLDER` | Optional (per model) | Path to original nnU-Net v2 50-epoch folder containing `plans.json`, `dataset.json`, and `fold_0/checkpoint_best.pth` (`sha256: db920fce...d3b80`) |
| `CRANIOVISION_SWIN_CHECKPOINT` | Optional (per model) | Path to scratch SwinUNETR `best.pt` (`sha256: f9f694f1...72692`) |
| `CRANIOVISION_DATA_DIR` | Optional | Local BraTS-format directory (one folder per case) for Fold 0 inner-validation demo loading |
| `CRANIOVISION_ATLAS_DIR` | Optional | Directory containing user-supplied FSL `HarvardOxford-{cort,sub}-maxprob-thr25-1mm.nii.gz` files (defaults to git-ignored `atlas_data/`) |
| `CRANIOVISION_DEVICE` | Optional | Inference device: `cpu` (default) or `cuda:0` |

Additional optional overrides: `CRANIOVISION_JOB_DIR` (defaults to ignored `outputs/prototype_jobs`), `CRANIOVISION_ATLAS_TEMPLATE_DIR` / `CRANIOVISION_ATLAS_CACHE_DIR`, and `CRANIOVISION_TORCH_THREADS` (defaults to `4`).

### 3. Run the Workstation Locally

Start the FastAPI backend (loopback only, no user accounts, single-job serial queue):

```powershell
$env:CRANIOVISION_ATTENTION_CHECKPOINT = "/path/to/m3e/best.pt"
$env:CRANIOVISION_NNUNET_FOLDER = "/path/to/nnunet-50ep-pilot"
$env:CRANIOVISION_SWIN_CHECKPOINT = "/path/to/swin-scratch/best.pt"
$env:CRANIOVISION_DATA_DIR = "/path/to/BraTS2024_small_dataset"
$env:CRANIOVISION_ATLAS_DIR = "/path/to/harvard-oxford-atlases"
$env:CRANIOVISION_DEVICE = "cpu"

.venv/Scripts/python -m uvicorn main:app --app-dir backend --host 127.0.0.1 --port 8000
```

Start the Next.js frontend in a second terminal (`predev` automatically prepares the local PDF.js worker):

```powershell
npm --prefix frontend run dev
```

Open `http://localhost:3000`. Uploaded case folders should contain four co-registered `.nii` or `.nii.gz` volumes sharing a common prefix with suffixes `-t1n`, `-t1c`, `-t2w`, `-t2f` (plus optional `-seg`).

### Realistic Compute Expectations (CPU vs. GPU)

Full 3D volume processing uses several GB of RAM and runs one job at a time on the backend:

| Operation (Single `182×218×182` Scan) | Typical CPU Host (4 Threads) | Typical CUDA GPU | Notes |
| :--- | :--- | :--- | :--- |
| **Attention U-Net M3E inference** | `~50 s` | Few seconds | Sliding-window native-space inference |
| **SwinUNETR scratch inference** | `~1–2 min` | Tens of seconds | Higher VRAM requirement than Attention U-Net |
| **nnU-Net v2 50-epoch inference** | `~5 min` | Tens of seconds | Uses 8-view mirror TTA across sliding windows |
| **Experimental Grad-CAM (2D + 3D)** | `~50–70 s` | `< 10 s` | `~55 s` Attention U-Net, `~70 s` nnU-Net v2 on CPU; cached per `(job, class)` |
| **MNI152NLin6Asym SyN registration** | `~55–75 s` (uncached) | `~55–75 s` (CPU ANTs) | Lesion/cavity-masked SyN; cached deterministically by scan content digest |

### Tests & Frontend Verification

```powershell
.venv/Scripts/python -m pytest
npm --prefix frontend run type-check
npm --prefix frontend run build
```

---

## Milestones & Roadmap

### Completed Milestones

- **Data & Metric Integrity:** Audited the 200-scan BraTS-GLI 2024 post-treatment subset, established conservative patient-grouped 5-fold splits with a locked Fold 0 outer test, and enforced exact 5-label (`BG`, `NETC`, `SNFH`, `ET`, `RC`) and derived `TC`/`WT` (excluding `RC`) evaluation semantics.
- **Fold 0 Inner-Validation Benchmarks:** Trained and reviewed Attention U-Net M3E, scratch SwinUNETR (plus 8-view mirror TTA and CT SSL initialization ablations), and nnU-Net v2 reduced-budget 50-epoch pilots (plus seed-2026 stability check), and evaluated & withheld a 5-label hard-mask majority ensemble under predeclared UI gates.
- **CranioVision v2.2 Research Workstation:** Delivered synchronized 3-model switching, native NIfTI exports, Model Differences, read-only unified 3-model Case Comparison PDF with PDF.js preview, QC-gated `MNI152NLin6Asym` alignment + exploratory Harvard–Oxford (`thr25`) atlas context, and opt-in patient-native 2D/3D scalar Grad-CAM.

### Open Research Questions & Roadmap

- **Multi-Fold & Locked Outer-Test Evaluation:** Extend benchmarks across Folds 1–4 and conduct a single prespecified evaluation on the locked Fold 0 outer-test set only after modeling protocols are frozen.
- **Training Budget & Calibrated Ensembling:** Investigate full-budget nnU-Net training schedules and calibrated probability-level ensembling (with empty-reference false-positive control) rather than hard-mask voting.
- **Postoperative Registration Validation:** Benchmark local sulcal/subcortical alignment accuracy around resection cavities and mass effect against independent anatomical landmarks.
- **External Generalization & Uncertainty:** Evaluate out-of-cohort performance (e.g., postoperative glioma cohorts such as MU-Glioma-Post) and calibrated voxel/case-level uncertainty.

---

## Contributing

Contributions, reproducible bug reports, and research discussions are welcome. Please review [CONTRIBUTING.md](CONTRIBUTING.md) for local setup details, branch conventions, required checks, and strict research guardrails (never commit MRI volumes, checkpoints, atlas NIfTIs, or generated PDFs, and never touch the locked Fold 0 outer-test partition).

---

## Licensing & Third-Party Attribution

### Source Code License & Clinical Disclaimer

CranioVision's source code is released under the **MIT License** ([LICENSE](LICENSE)), accompanied by the **Additional Clinical Use Disclaimer** appended to `LICENSE`: the software is intended for academic research purposes only, has not been validated as a medical device, and is not approved for clinical diagnosis, treatment planning, or patient-facing decisions.

### Non-Redistributed Third-Party Datasets, Templates, Atlases & Libraries

The MIT License applies **only** to CranioVision's own source code and documentation. External datasets, templates, and atlases are **not redistributed** in this repository and remain subject to their respective licenses and usage terms:

| Component | Redistributed Here? | License / Terms | Notes & Required Citations |
| :--- | :---: | :--- | :--- |
| **BraTS 2024 (GLI Post-Treatment)** | No (split IDs/checksums only) | BraTS non-commercial research terms | Users must obtain MRI data independently under BraTS challenge terms |
| **TemplateFlow `MNI152NLin6Asym`** (`res-01` brain T1w & mask) | No (fetched at runtime) | **CC0 1.0 Universal** (Public Domain) | Canonicalized locally from `RAS` to `LAS` with zero interpolation error |
| **FSL Harvard–Oxford Cortical & Subcortical Atlases** (`maxprob-thr25-1mm`) | **No (zero atlas NIfTIs tracked)** | **FSL Academic / Non-Commercial License** (University of Oxford FMRIB) | Commercial use requires a separate FSL license. Cite Desikan et al. (2006), Makris et al. (2006), Frazier et al. (2005), and Goldstein et al. (2007) |
| **Core Open-Source Libraries & Fonts** | No (installed via `pip`/`npm` or CDN) | Permissive OSS licenses | PyTorch (`BSD-3-Clause`), MONAI (`Apache-2.0`), nnU-Net v2 (`Apache-2.0`), ANTsPy (`Apache-2.0`), Plotly (`MIT`), ReportLab (`BSD-3-Clause`), PDF.js / `pdfjs-dist` (`Apache-2.0`), `@niivue/niivue` (`BSD-2-Clause`), Next.js / React / Three.js (`MIT`), Inter & JetBrains Mono fonts (`SIL OFL 1.1` via Google Fonts) |

---

## Citation & References

If you reference CranioVision in academic work, please cite:

```bibtex
@software{ranasinghe2026craniovision,
  author       = {Ranasinghe, D. P. Heshan},
  title        = {CranioVision: Multimodal 3D Post-Treatment Glioma MRI Segmentation and Research Workstation},
  year         = {2026},
  version      = {2.2},
  url          = {https://github.com/DPHeshanRanasinghe/CranioVision},
  note         = {Ongoing academic research prototype; Fold 0 inner-validation development release}
}
```

### Key References

1. de Verdier et al. (2024). *The 2024 Brain Tumor Segmentation (BraTS) Challenge: Glioma Segmentation on Post-treatment MRI.* arXiv:2405.18368.
2. Baid et al. (2021). *The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor Segmentation and Radiogenomic Classification.* arXiv:2107.02314.
3. Oktay et al. (2018). *Attention U-Net: Learning Where to Look for the Pancreas.* arXiv:1804.03999.
4. Hatamizadeh et al. (2022). *Swin UNETR: Swin Transformers for Semantic Segmentation of Brain Tumors in MRI Images.* arXiv:2201.01266.
5. Isensee et al. (2021). *nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation.* Nature Methods 18(2):203–211.
6. Avants et al. (2008). *Symmetric diffeomorphic image registration with cross-correlation: Evaluating automated labeling of elderly and neurodegenerative brain.* Medical Image Analysis 12(1):26–41.
7. Selvaraju et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV 2017.
8. Desikan et al. (2006). *An automated labeling system for subdividing the human cerebral cortex on MRI scans into gyral based regions of interest.* NeuroImage 31(3):968–980.
9. Makris et al. (2006). *Decreased volume of left and total anterior insular lobule in schizophrenia.* Schizophrenia Research 83(2–3):155–171.
10. Frazier et al. (2005). *Structural brain magnetic resonance imaging of limbic and thalamic volumes in pediatric bipolar disorder.* American Journal of Psychiatry 162(7):1256–1265.
11. Goldstein et al. (2007). *Hypothalamic abnormalities in schizophrenia: Sex effects and genetic vulnerability.* Biological Psychiatry 61(8):935–945.

---

**Author:** D. P. Heshan Ranasinghe — Department of Electronic and Telecommunication Engineering, Faculty of Engineering, University of Moratuwa, Sri Lanka.
