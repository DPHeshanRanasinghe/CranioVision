# Contributing to CranioVision

Thank you for your interest in contributing to **CranioVision**, an ongoing academic research workstation for multimodal 3D post-treatment glioma MRI segmentation and anatomical visualization.

---

## Research Guardrails & Scope

Because CranioVision tracks reproducible medical-imaging experiments alongside its local workstation, every contribution must respect the following guardrails:

1. **Never commit restricted, binary, or generated artifacts.**
   - Do **not** commit MRI scans or masks (`*.nii`, `*.nii.gz`, `*.dcm`), trained model checkpoints (`*.pt`, `*.pth`, `*.ckpt`, `*.safetensors`), FSL Harvard–Oxford or MNI template NIfTI files, generated PDF reports, local caches, or environment secrets.
   - Verify `git status` before opening a pull request so git-ignored directories (`data/raw/`, `atlas_data/`, `models/`, `outputs/`) remain untracked.
2. **Keep the Fold 0 outer-test split strictly locked.**
   - In [data/splits/brats_gli_2024_5fold_patient_grouped_v1.json](data/splits/brats_gli_2024_5fold_patient_grouped_v1.json), the 41 Fold 0 outer-test scans (8 base-ID groups) are reserved for a future prespecified final evaluation.
   - Never tune hyperparameters, select checkpoints, debug visualizations, or publish exploratory metrics on the locked outer-test partition. Use Fold 0 inner validation (`41` scans / `8` groups) or synthetic unit-test fixtures instead.
3. **Preserve the corrected 5-label BraTS-GLI 2024 schema.**
   - Raw discrete labels are strictly `{0: BG, 1: NETC, 2: SNFH, 3: ET, 4: RC}`.
   - Derived regions are `TC = NETC + ET ({1, 3})` and `WT = NETC + SNFH + ET ({1, 2, 3})`, **strictly excluding `RC ({4})`**.
   - Keep compartment volume measurements (`mL`) and evaluation metrics authoritative in native patient MRI space, and never substitute one model's outputs for another.
4. **Maintain scientific honesty and Research-Use-Only framing.**
   - Never describe CranioVision, its segmentations, Grad-CAM maps, or exploratory Harvard–Oxford atlas overlays as clinically validated, diagnostic, or suitable for surgical risk assessment.
   - Keep all reported metrics reproducible and tied to explicit cohort partitions, checkpoint digests, and metric definitions.

---

## Local Development Setup

### Prerequisites

- **Python 3.11 or 3.12** (64-bit)
- **Node.js 20+** and `npm`

### Install Dependencies

From the repository root (PowerShell examples; adapt venv activation for bash/zsh):

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt -r backend/requirements.txt "monai==1.5.2" "nnunetv2==2.6.4" "numpy<2.4"
npm --prefix frontend ci
```

### Environment Variables

The backend verifies checkpoint SHA-256 digests before loading any model weights ([backend/services/corrected_inference.py](backend/services/corrected_inference.py)):

| Variable | Description |
| :--- | :--- |
| `CRANIOVISION_ATTENTION_CHECKPOINT` | Local path to frozen Attention U-Net M3E `best.pt` |
| `CRANIOVISION_NNUNET_FOLDER` | Local path to frozen nnU-Net v2 50-epoch results directory |
| `CRANIOVISION_SWIN_CHECKPOINT` | Local path to frozen scratch SwinUNETR `best.pt` |
| `CRANIOVISION_DATA_DIR` | Optional local BraTS-format dataset directory for inner-validation demos |
| `CRANIOVISION_ATLAS_DIR` | Optional directory holding user-supplied FSL Harvard–Oxford `maxprob-thr25-1mm` NIfTIs |
| `CRANIOVISION_DEVICE` | `cpu` (default) or `cuda:0` |

Start the backend and frontend in separate terminals:

```powershell
# Terminal 1 — FastAPI backend
.venv/Scripts/python -m uvicorn main:app --app-dir backend --host 127.0.0.1 --port 8000

# Terminal 2 — Next.js frontend
npm --prefix frontend run dev
```

Unit tests are designed to run with synthetic fixtures and mocks without requiring local MRI scans or model checkpoints.

---

## Branch Conventions

| Branch | Purpose |
| :--- | :--- |
| `main` | Stable, verified public releases |
| `develop` | Active integration branch for workstation and core pipeline changes |
| `research` | Experimental protocols, training notebooks, and feasibility/audit documentation |
| Topic branches | Short-lived branches created from `develop` (or `research`), named `feat/<topic>`, `fix/<topic>`, `docs/<topic>`, or `exp/<topic>` |

Target pull requests to `develop` for application/library changes and `research` for standalone experimental documentation unless otherwise coordinated.

---

## Running Checks & Tests

Run the Python test suite and frontend verification checks before submitting a pull request:

```powershell
# Full Python test suite
.venv/Scripts/python -m pytest

# Targeted workstation & v2.2 regression suites
.venv/Scripts/python -m pytest -v tests/test_prototype_dashboard.py tests/test_case_report_pdf.py tests/test_atlas_registration_v2.py tests/test_gradcam_3d_v2.py tests/test_ensemble_v2.py

# Frontend TypeScript check and production build
npm --prefix frontend run type-check
npm --prefix frontend run build
```

---

## Bug Reports & Issues

When opening an issue, please include enough context to reproduce the problem cleanly:

- Operating system and hardware (CPU threads, RAM, and GPU/VRAM if using CUDA)
- Exact versions of Python, PyTorch, MONAI, `nnunetv2`, and Node.js
- Whether running on `cpu` or `cuda`
- Minimal reproduction steps and exact error tracebacks or API responses
- **Never attach real patient MRI scans, private datasets, or personally identifiable information**

---

## Pull Request Expectations

Before requesting review, verify that your PR meets the following checklist:

- [ ] Changes are focused, clearly motivated, and scoped to a single feature, fix, or documentation update.
- [ ] All relevant `pytest` suites pass, and any frontend edits pass `npm --prefix frontend run type-check` and `npm --prefix frontend run build`.
- [ ] New behavior, bug fixes, or schema/QC guards include unit tests.
- [ ] Zero MRI data, checkpoints, atlas NIfTIs, generated PDFs, local machine paths, or personal notes are included in the diff.
- [ ] Documentation (`README.md` or relevant files in `research/`) is updated if public behavior, environment variables, or scientific disclosures changed.
- [ ] Third-party licenses and attributions (MIT code, CC0 TemplateFlow templates, FSL non-commercial Harvard–Oxford atlases, BraTS data terms) are respected.

By contributing code or documentation to this repository, you agree that your contributions will be licensed under the repository's [MIT License](LICENSE) (including its Additional Clinical Use Disclaimer).
