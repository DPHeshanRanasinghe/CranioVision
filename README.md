<div align="center">

# CranioVision

**Multimodal 3D Post-Treatment Glioma MRI Segmentation and Visualization**

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MONAI](https://img.shields.io/badge/MONAI-00A98F)](https://monai.io/)
[![Status](https://img.shields.io/badge/Status-Ongoing%20Research-475569)](#project-status)

[Current evaluation](#current-evaluation) · [Limitations](#limitations) · [Demo](#demo) · [Legacy setup](#legacy-prototype-setup)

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

Epochs are displayed starting at 1. Epochs and update counts are not equivalent across pipelines: the Attention U-Net and SwinUNETR experiments use 118 updates per epoch with batch size 1; nnU-Net uses 250 with batch size 2. The nnU-Net runs are reduced-budget pilots, not the standard 1,000-epoch recipe.

The best observed development result is 0.7461 for the reduced-budget nnU-Net v2 pilot. The second nnU-Net run provides a limited stability check, not multi-fold validation or a controlled seed-only comparison with the original unseeded run.

Eight-view mirror TTA did not improve SwinUNETR's primary metric (0.6581 → 0.6451), so ordinary inference remains its reference. Present-reference Macro-4 Dice was nearly unchanged (0.7565 → 0.7563), while penalized HD95 worsened (56.32 → 60.82 mm). These are different metrics: Dice measures overlap, not classification accuracy, and defined-only HD95 excludes empty-prediction/empty-reference errors that the penalized measure includes.

### Evidence and reproducibility

The corrected five-class research pipeline and detailed reviews are on [`develop`](https://github.com/DPHeshanRanasinghe/CranioVision/tree/develop). The legacy application on `main` has not been established as a deployment of these research checkpoints.

The following links pin the reviewed documentation to research commit `fc8827eb029365395b8b30bc54dc617a6d3ada84`:

- [Attention U-Net M3E results](https://github.com/DPHeshanRanasinghe/CranioVision/blob/fc8827eb029365395b8b30bc54dc617a6d3ada84/research/audit/MILESTONE_3E_RESULTS_REVIEW.md)
- [nnU-Net v2 Fold 0 results](https://github.com/DPHeshanRanasinghe/CranioVision/blob/fc8827eb029365395b8b30bc54dc617a6d3ada84/research/training/NNUNET_V2_FOLD0_PILOT_RESULTS_REVIEW.md)
- [nnU-Net seed-2026 stability review](https://github.com/DPHeshanRanasinghe/CranioVision/blob/fc8827eb029365395b8b30bc54dc617a6d3ada84/research/training/NNUNET_V2_FOLD0_SEED2026_STABILITY_REVIEW.md)
- [SwinUNETR baseline review](https://github.com/DPHeshanRanasinghe/CranioVision/blob/fc8827eb029365395b8b30bc54dc617a6d3ada84/research/training/SWIN_UNETR_FOLD0_RESULTS_REVIEW.md)
- [SwinUNETR mirror-TTA review](https://github.com/DPHeshanRanasinghe/CranioVision/blob/fc8827eb029365395b8b30bc54dc617a6d3ada84/research/training/SWIN_UNETR_FOLD0_MIRROR_TTA_RESULTS_REVIEW.md)

MRI data, trained checkpoints, predictions, and executed private review artifacts are not distributed in this repository. Historical claims such as **0.7929 Dice on 30 test cases**, legacy ensemble scores, and legacy label mappings are superseded and must not be cited as results of this corrected evaluation.

### Limitations

- The architectures were evaluated as different pipelines, with different training budgets and checkpoint-selection methods. This is not a controlled architecture-only comparison.
- The 41 outer-test scans across eight groups remain locked. Outer-test evaluation and the multi-fold benchmark are pending.
- The corrected research pipeline has not yet evaluated an ensemble. Legacy ensemble results do not form part of this evaluation.
- All 200 case IDs match unique training rows in the official BraTS supplementary metadata. The data were obtained through a Kaggle mirror; MRI/mask content equivalence to the corrected official archive remains unverified. Base-ID grouping is a conservative leakage safeguard; complete patient-identity mappings have not been independently established.
- This is an ongoing research prototype, not a clinically validated system or a claim of state-of-the-art performance.

## Project Status

The current focus is improving the research pipeline, evaluation methodology and segmentation experiments before locked outer-test evaluation. Visualization features from the earlier prototype are retained for exploration; their compatibility with the corrected pipeline and clinical utility have not been established here.

## Demo

[![CranioVision demo preview](assets/demo-preview.gif)](assets/demo.mp4)

https://github.com/user-attachments/assets/5bd59055-36f9-4f7d-a35e-44a9899f52cf

The retained demo illustrates the earlier visualization prototype, including a legacy ensemble interface. It is not evidence for the corrected research evaluation.

---

<details>
<summary>Legacy prototype setup and repository layout (historical implementation)</summary>

The following setup describes the earlier software prototype, not the corrected evaluation pipeline. In particular, references to legacy DynUNet checkpoints, ensemble inference, demonstrations, or reports must not be interpreted as corrected nnU-Net v2 evaluation or clinical validation. Commands and assets have not been revalidated against the corrected pipeline.

## Legacy prototype setup

> Both `main` and `develop` carry the complete runnable tree, including
> `src/` (ML pipeline), `backend/` (FastAPI), `frontend/` (Next.js), and `tests/`.
> Use `main` for the shared baseline and `develop` for ongoing development.
> The former `dev` branch has been merged into `develop` and retired.

```bash
git clone https://github.com/DPHeshanRanasinghe/CranioVision.git
cd CranioVision
```

### What is *not* in the repository

Three things the system needs cannot be committed. Get them before you start —
each one fails only at the point of use, not at startup, so a missing asset
looks like a broken feature rather than a missing file.

| Asset | Path | How to get it | Size |
|---|---|---|---|
| Model checkpoints | `models/` | Not public — request from the maintainers, or train your own (see `src/cranovision/training/`) | ~455 MB |
| BraTS 2024 cases | `data/raw/BraTS2024_small_dataset/<CASE_ID>/` | [BraTS 2024 on Synapse](https://www.synapse.org/brats2024) — registration and a data-use agreement are required | ~250 MB/case |
| Atlas templates | `atlas_data/` | `python -m src.cranovision.atlas.download` | ~4 MB |

`models/` must contain exactly these three files, named exactly:

```
models/attention_unet_best.pth
models/swin_unetr_best.pth
models/nnunet_best.pth
```

Each BraTS case folder must contain the four modalities, and optionally the
ground-truth segmentation — supply `-seg` and the UI additionally reports Dice
against it:

```
data/raw/BraTS2024_small_dataset/BraTS-GLI-02062-100/
├── BraTS-GLI-02062-100-t1n.nii     required
├── BraTS-GLI-02062-100-t1c.nii     required
├── BraTS-GLI-02062-100-t2w.nii     required
├── BraTS-GLI-02062-100-t2f.nii     required
└── BraTS-GLI-02062-100-seg.nii     optional — enables "Dice vs GT"
```

Anything you drop in there is picked up automatically: `GET /demo-cases` scans
the folder, so the dropdown in the UI needs no configuration.

### Prerequisites

- **Python 3.11**
- **Node 18+**
- **Docker Desktop** — only for the result cache; the system runs without it,
  just slowly
- A CUDA GPU is optional. Everything runs on CPU; a full analysis is ~9 minutes
  on CPU versus ~2 minutes on a 4 GB GPU.

### First-time setup — from the repo root

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt
.venv/Scripts/pip install -r backend/requirements.txt
.venv/Scripts/python -m src.cranovision.atlas.download
cd frontend && npm ci && cd ..
```

On Linux/macOS the venv binaries live in `.venv/bin/` rather than
`.venv/Scripts/`.

Two dependencies are easy to miss and produce confusing failures if absent:
`antspyx` (atlas registration — without it you get predictions but no
anatomical labelling and no tumour meshes) and `reportlab` (PDF reports —
without it `POST /jobs/{id}/report` fails). Both are in `requirements.txt`;
`redis` is in `backend/requirements.txt`.

Check the install found your data and device:

```bash
.venv/Scripts/python -m src.cranovision.config
```

### Start it up — three terminals

```bash
cd backend && docker compose up -d
docker compose ps
```

```bash
cd backend
uvicorn main:app --reload --reload-dir . --reload-dir ../src --port 8000
```

```bash
cd frontend && npm run dev
```

Start Redis first so the backend connects to it on boot, and wait for
`docker compose ps` to report **healthy** before starting the backend.

Open <http://localhost:3000>. Confirm the backend found everything:

```bash
curl http://localhost:8000/cache/status
curl http://localhost:8000/demo-cases
```

The first should report `"reachable": true`, the second should list your case
folders.

`--reload-dir ../src` is not optional if you intend to edit the pipeline:
uvicorn watches only its own directory by default, so changes under `src/`
silently have no effect.

### Warm the cache before a demo

A cold analysis is ~9 minutes on CPU; a cached replay is ~3 seconds. Warm every
demo case once, ahead of time:

```bash
cd backend
python scripts/warm_demo_cache.py
```

`--cases <CASE_ID>` warms one case; `--force` re-warms from scratch.

Warm through this script rather than by clicking in the UI: it runs analysis →
Grad-CAM → report in that order, so a case comes out fully warm. A case warmed
without Grad-CAM pays ~150 s the first time someone clicks XAI or Report.

### Cache management

| Goal | Command |
|---|---|
| What is cached | `curl http://localhost:8000/cache/status` |
| Drop all cached cases | `curl -X POST http://localhost:8000/cache/flush` |
| Same, from the container | `docker exec craniovision-cache redis-cli FLUSHALL` |
| Stop the cache, **keep** data | `cd backend && docker compose down` |
| Stop and **destroy** data | `cd backend && docker compose down -v` |
| Run without the cache | `DEMO_CACHE=0 uvicorn main:app --port 8000` |

The cache lives on a named Docker volume, so `docker compose down` — or a
Docker restart — **keeps** your warmed cases. Use `down -v` when you actually
want them gone. Cache keys are a SHA-256 of the input scan bytes, so a renamed
case still hits, and a folder reused with different scans misses rather than
serving the previous patient's result.

**Flush after changing report or pipeline code** — otherwise you will be served
the PDF generated by the old code.

### Running the tests

```bash
.venv/Scripts/python -m pytest tests/ -v
```

The inference tests need the checkpoints present.

### Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `RuntimeError: No model checkpoints found` | `models/` empty | Place the three `.pth` files there, named exactly as above |
| `/demo-cases` returns an empty list | No case folders, or modality files misnamed | Each case folder needs all four `-t1n/-t1c/-t2w/-t2f` volumes |
| `ModuleNotFoundError: ants` / `reportlab` / `redis` | Deps not installed, or only the root requirements were | Re-run both `pip install -r` lines |
| Predictions appear but no anatomy and no 3D tumour | `antspyx` missing, or `atlas_data/` empty | Install `antspyx`; run the atlas download module |
| Report button fails, `OPTIONS ... 400` in the log | Frontend on a port the backend does not allow | Any `localhost` port is accepted now; check nothing else occupies 3000 so you know which port you are on |
| Every run takes ~9 min | Redis unreachable, or case not warmed | Check `/cache/status`; look for `[demo-cache]` lines in the backend log |
| `cache/status` shows `count: 0` after warming | Backend was started before Redis | Restart the backend |
| Job disappears mid-run | `--reload` restarted the server on a file save | Do not edit backend source while a job is running |
| Code changes to `src/cranovision/` have no effect | `--reload` only watches its own directory by default | Start with `--reload-dir . --reload-dir ../src`, or restart the backend |
| Changes still have no effect after restarting | An **orphaned uvicorn worker** is still holding port 8000 and answering requests | List the PIDs listening on 8000; if more than one, kill each and confirm the port is free before starting one server |

---

## Legacy prototype repository layout

```
CranioVision/
├── src/cranovision/     ML pipeline
│   ├── config.py        Single source of truth: paths, labels, device
│   ├── data/            BraTS scanning/splitting + MONAI transforms
│   ├── models/          Attention U-Net, SwinUNETR, DynUNet factories
│   ├── training/        Train loop and metrics
│   ├── inference/       Prediction, ensemble, Grad-CAM, MC-dropout
│   ├── atlas/           ANTs to MNI152, Harvard-Oxford, eloquent cortex
│   ├── reporting/       Clinical PDF generation
│   ├── analysis/        Research measurement scripts (not in the product path)
│   └── pipeline.py      The orchestrator everything else hangs off
├── backend/             FastAPI server + Redis demo cache  -> backend/README.md
├── frontend/            Next.js dashboard                  -> frontend/README.md
├── research/            Validation study, evidence review, decision log
├── tests/               Pytest suite
├── data/  models/  atlas_data/  outputs/    (untracked — see above)
```

The layout above describes the earlier prototype, including legacy ensemble and visualization code; it is not a specification of the corrected evaluation pipeline.

---

</details>

## Tools Used

| Domain | Tool |
|---|---|
| Deep learning | PyTorch; environment versions recorded separately for each experiment |
| Medical imaging primitives | MONAI; SwinUNETR experiments pin 1.5.2 |
| Volume IO | nibabel, SimpleITK |
| Atlas registration | ANTs (antspyx) |
| Visualization | matplotlib, Plotly (Mesh3d), scikit-image, Three.js |
| Frontend | Next.js 14, React 18, TypeScript, Tailwind CSS |
| Backend | FastAPI, Pydantic, Server-Sent Events |
| Reporting | reportlab |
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

