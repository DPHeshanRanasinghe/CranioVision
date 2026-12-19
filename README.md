<div align="center">

# CranioVision

**Multimodal 3D Post-Treatment Glioma MRI Segmentation and Visualization**

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MONAI](https://img.shields.io/badge/MONAI-00A98F)](https://monai.io/)
[![Status](https://img.shields.io/badge/Status-Ongoing%20Research-475569)](#project-status)

[Current evaluation](#current-evaluation) · [Limitations](#limitations) · [Demo](#demo) · [Run locally](#run-locally)

</div>

CranioVision is a research prototype for multimodal 3D post-treatment glioma MRI segmentation and visualization. It investigates Attention U-Net, SwinUNETR and nnU-Net v2 on a fixed, conservatively grouped BraTS 2024-derived subset. Development is ongoing. This project is not clinically validated and makes no claim of state-of-the-art performance.

## Current Evaluation

### Data and labels

- MRI inputs: T1n, T1c, T2w, T2-FLAIR.
- Five labels: background, NETC, SNFH, enhancing tissue (ET), and resection cavity (RC).
- Fixed subset: 200 scans across 39 base-ID groups, conservatively grouped to prevent known same-group split overlap.

| Fold 0 partition | Scans | Base-ID groups |
| :--- | ---: | ---: |
| Training | 118 | 23 |
| Inner validation | 41 | 8 |
| Outer test (locked) | 41 | 8 |
| Total | 200 | 39 |

### Primary metric and results

The primary metric is **patient-averaged Macro-4 All-State Dice**: average Dice across the four regions for each scan, average scans within each base-ID group, then give each group equal weight. Regions are ET = {3}, TC = {1, 3}, WT = {1, 2, 3}, and RC = {4}; NETC and SNFH are also reported separately. Both-empty reference/prediction regions receive Dice 1; an empty reference with a nonempty prediction receives Dice 0. Thus, even a small false-positive region can affect this score.

All values below are **development results on the same 41-scan / eight-group Fold 0 inner-validation holdout**. This holdout has informed experiment selection; these are not independent final outer-test results or a completed multi-fold benchmark.

| Pipeline / experiment | Evaluated checkpoint / training budget | Inner-validation Macro-4 All-State Dice |
| :--- | :--- | ---: |
| Attention U-Net — selected M3E experiment, NETC-weighted CE | Best epoch 17 / 2,006 updates; stopped after 27 epochs | 0.6065 |
| SwinUNETR — trained from scratch, ordinary inference | Best epoch 28 / 3,304 updates; stopped after 38 epochs | 0.6581 |
| nnU-Net v2 — reduced-budget 50-epoch pilot | Epoch 50 / 12,500 updates; best and final weights identical | **0.7461** |
| nnU-Net v2 — second run, explicit seed 2026 | Epoch 50 / 12,500 updates; best and final weights identical | 0.7433 |
| SwinUNETR — eight-view mirror TTA | Same frozen epoch-28 checkpoint; no retraining | 0.6451 |
| SwinUNETR — CT self-supervised encoder initialization | Best epoch 32 / 3,776 updates; stopped after 42 epochs | 0.6455 |

Epochs are displayed starting at 1. Epochs and update counts are not equivalent across pipelines: the Attention U-Net and SwinUNETR experiments use 118 updates per epoch with batch size 1; nnU-Net uses 250 with batch size 2. The nnU-Net runs are reduced-budget pilots, not the standard 1,000-epoch recipe.

The best observed development result is 0.7461 for the reduced-budget nnU-Net v2 pilot. The second nnU-Net run provides a limited stability check, not multi-fold validation or a controlled seed-only comparison with the original unseeded run.

Eight-view mirror TTA did not improve SwinUNETR's primary metric (0.6581 → 0.6451), so ordinary inference remains its reference. Present-reference Macro-4 Dice was nearly unchanged (0.7565 → 0.7563), while penalized HD95 worsened (56.32 → 60.82 mm). These are different metrics: Dice measures overlap, not classification accuracy, and defined-only HD95 excludes empty-prediction/empty-reference errors that the penalized measure includes.

### Evidence and reproducibility

The corrected five-class research pipeline and its reviews are in [research/](research/). The local prototype uses the M3E Attention U-Net, original nnU-Net v2 pilot, and scratch SwinUNETR checkpoints listed above.

The following links pin the reviewed documentation to research commit `fc8827eb029365395b8b30bc54dc617a6d3ada84`:

- [Attention U-Net M3E results](https://github.com/DPHeshanRanasinghe/CranioVision/blob/fc8827eb029365395b8b30bc54dc617a6d3ada84/research/audit/MILESTONE_3E_RESULTS_REVIEW.md)
- [nnU-Net v2 Fold 0 results](https://github.com/DPHeshanRanasinghe/CranioVision/blob/fc8827eb029365395b8b30bc54dc617a6d3ada84/research/training/NNUNET_V2_FOLD0_PILOT_RESULTS_REVIEW.md)
- [nnU-Net seed-2026 stability review](https://github.com/DPHeshanRanasinghe/CranioVision/blob/fc8827eb029365395b8b30bc54dc617a6d3ada84/research/training/NNUNET_V2_FOLD0_SEED2026_STABILITY_REVIEW.md)
- [SwinUNETR baseline review](https://github.com/DPHeshanRanasinghe/CranioVision/blob/fc8827eb029365395b8b30bc54dc617a6d3ada84/research/training/SWIN_UNETR_FOLD0_RESULTS_REVIEW.md)
- [SwinUNETR mirror-TTA review](https://github.com/DPHeshanRanasinghe/CranioVision/blob/fc8827eb029365395b8b30bc54dc617a6d3ada84/research/training/SWIN_UNETR_FOLD0_MIRROR_TTA_RESULTS_REVIEW.md)

[The CT encoder-transfer review](research/training/SWIN_UNETR_FOLD0_CT_SSL_INIT_RESULTS_REVIEW.md) documents the regional trade-offs behind keeping the scratch SwinUNETR as the reference.

MRI data, trained checkpoints, predictions, and executed private review artifacts are not distributed in this repository. Historical claims such as **0.7929 Dice on 30 test cases**, legacy ensemble scores, and legacy label mappings are superseded and must not be cited as results of this corrected evaluation.

### Limitations

- The architectures were evaluated as different pipelines, with different training budgets and checkpoint-selection methods. This is not a controlled architecture-only comparison.
- The 41 outer-test scans across eight groups remain locked. Outer-test evaluation and the multi-fold benchmark are pending.
- The corrected research pipeline has not yet evaluated an ensemble. Legacy ensemble results do not form part of this evaluation.
- All 200 case IDs match unique training rows in the official BraTS supplementary metadata. The data were obtained through a Kaggle mirror; MRI/mask content equivalence to the corrected official archive remains unverified. Base-ID grouping is a conservative leakage safeguard; complete patient-identity mappings have not been independently established.
- This is an ongoing research prototype, not a clinically validated system or a claim of state-of-the-art performance.

## Project Status

The original CranioVision dashboard now runs three frozen development checkpoints with the corrected label schema. It supports case-folder uploads, Fold 0 inner-validation demos, individual runs or comparison by switching predictions for the same case, native MRI slices, the interactive 3D viewer, and downloadable NIfTI masks and research PDFs. The research record remains under [research/](research/).

## Demo

The [archived GIF](assets/demo-preview.gif) and [archived video](assets/demo.mp4) show the earlier dashboard flow. They include the historical ensemble, atlas risk overlays, Grad-CAM and clinical PDF. The restored dashboard uses the corrected checkpoints, native-space output and a research PDF.

## Run locally

Use Python 3.11 or 3.12 and Node.js 20 or later. These commands use PowerShell from the repository root.

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt -r backend/requirements.txt "monai==1.5.2" "nnunetv2==2.6.4" "numpy<2.4"
npm --prefix frontend ci
```

For an NVIDIA GPU, install the PyTorch build appropriate for your machine. Select CPU or CUDA explicitly. Full-volume CPU inference can take several minutes and uses multiple GB of RAM. SwinUNETR needs more GPU memory than the earlier Attention U-Net. The application processes one inference job at a time.

### Configure the frozen artifacts

Provide trusted local copies of the matching recovered artifacts. The API checks SHA-256 before deserializing any checkpoint.

| Environment variable | Artifact |
| --- | --- |
| `CRANIOVISION_ATTENTION_CHECKPOINT` | M3E `m3e_fold0_instancenorm_cew5_50ep/checkpoints/best.pt` |
| `CRANIOVISION_NNUNET_FOLDER` | Original nnU-Net results directory `nnUNetTrainer_50epochs_SaveEveryEpoch__nnUNetPlans__3d_fullres`, containing `plans.json`, `dataset.json`, and `fold_0/checkpoint_best.pth` |
| `CRANIOVISION_SWIN_CHECKPOINT` | Scratch `swin_unetr_fold0_baseline/checkpoints/best.pt`, displayed epoch 28 |
| `CRANIOVISION_DATA_DIR` | Optional BraTS subset root, with one directory per case |
| `CRANIOVISION_DEVICE` | `cpu` by default. Set `cuda:0` for a suitable GPU. |

The [checkpoint registry](backend/services/corrected_inference.py) lists the expected hashes. Missing artifacts appear as unavailable in the model selector. The nnU-Net adapter installs the original custom trainer into the active Python environment, which must be writable.

Start the backend in the terminal where the artifact paths are set.

```powershell
$env:CRANIOVISION_ATTENTION_CHECKPOINT = "D:\artifacts\m3e\best.pt"
$env:CRANIOVISION_NNUNET_FOLDER = "D:\artifacts\nnunet-original"
$env:CRANIOVISION_SWIN_CHECKPOINT = "D:\artifacts\swin-scratch\best.pt"
$env:CRANIOVISION_DATA_DIR = "D:\data\BraTS2024_small_dataset"
$env:CRANIOVISION_DEVICE = "cpu"
.venv/Scripts/python -m uvicorn main:app --app-dir backend --host 127.0.0.1 --port 8000
```

Start the frontend in another terminal.

```powershell
npm --prefix frontend run dev
```

Open the [local dashboard](http://localhost:3000). Choose a model or enable **Compare all available models**. Select a demo case or drop a case folder containing four co-registered `.nii` or `.nii.gz` files with a shared prefix and the suffixes `-t1n`, `-t1c`, `-t2w` and `-t2f`. Use skull-stripped inputs comparable to the development cohort. An optional `-seg` file supplies a reference mask for single-case Dice scoring. The same input is used for all checkpoints in a comparison. Inference uses the MRI channels and reference scoring happens afterward. The upload route rejects recognized locked Fold 0 groups. A file name alone cannot establish the identity of an arbitrary upload.

The prediction cards control the current case. Click a completed model to switch the viewer, metrics, and downloads together. Click a model that has yet to run to queue it using the same inputs. When at least two predictions finish, the comparison table shows their compartment volumes and available reference Dice. The agreement banner shows how often the completed models assign identical labels across the whole scan and within the union of their predicted regions. **Model differences** highlights conflicting labels on native MRI slices. These comparisons describe the model outputs. The research PDF records the selected checkpoint, predicted volumes and reference scores when available. The run URL can reopen a comparison while the same local server is running.

The workstation prioritizes the active scan, selected model, and native-space viewer. Use the compartment controls to isolate a surface, and the glossary for label definitions and measurement units. **Preview PDF** renders the selected model's report directly in the workstation. **Download Research PDF** saves the same report. The local setup commands copy the bundled PDF worker automatically during development and production builds.

The legacy Grad-CAM overlay used the earlier Attention U-Net as a shared explainer. A corrected-checkpoint explanation needs a class target and validation for the specific model being explained. The old ensemble used validation-derived weights from the earlier label scheme. A five-label ensemble needs a new fusion rule and a separate evaluation before it can be presented as a baseline. Atlas risk panels depend on an independently checked registration and risk workflow.

The server binds to loopback in these commands. It has no user accounts. Uploaded inputs and predictions remain on disk under ignored `outputs/prototype_jobs/` or the directory set by `CRANIOVISION_JOB_DIR`. Job links last for the current backend process. Tiny predicted structures can be omitted from the 3D surface rendering and stay visible in the slice overlay, volumes and NIfTI output.

## Tools Used

| Domain | Tool |
|---|---|
| Deep learning | PyTorch; environment versions recorded separately for each experiment |
| Medical imaging primitives | MONAI; SwinUNETR experiments pin 1.5.2 |
| Volume IO | nibabel, SimpleITK |
| Visualization | matplotlib, Plotly (Mesh3d), scikit-image |
| Frontend | Next.js 14, React 18, TypeScript, Tailwind CSS |
| Backend | FastAPI, Pydantic, Pillow |
| Testing | pytest |
| Version control | Git + GitHub (multi-branch workflow) |
| Compute | Local GTX 1650 (dev), Kaggle T4 (training) |

---



## Author

**Heshan Ranasinghe**
Electronic and Telecommunication Engineering
Faculty of Engineering, University of Moratuwa
Sri Lanka

---

## Key References

1. Oktay et al. (2018). *Attention U-Net: Learning Where to Look for the Pancreas.* arXiv:1804.03999
2. Hatamizadeh et al. (2022). *Swin UNETR: Swin Transformers for Semantic Segmentation of Brain Tumors in MRI Images.* arXiv:2201.01266
3. Isensee et al. (2021). *nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation.* Nature Methods 18(2):203-211.
4. Avants et al. (2008). *Symmetric diffeomorphic image registration with cross-correlation: Evaluating automated labeling of elderly and neurodegenerative brain.* Medical Image Analysis 12(1):26-41.
5. Selvaraju et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV 2017.
6. Desikan et al. (2006). *An automated labeling system for subdividing the human cerebral cortex on MRI scans into gyral based regions of interest.* NeuroImage 31(3):968-980.
7. Baid et al. (2021). *The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor Segmentation and Radiogenomic Classification.* arXiv:2107.02314.

---

## License

This repository is shared for **academic research and portfolio review purposes**. It is not licensed for clinical deployment, commercial use, or direct redistribution. Clinical deployment requires additional validation, regulatory approval, and a formal licensing arrangement with the author.

For research collaboration or licensing inquiries, please contact the author through institutional channels.
