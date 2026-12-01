# CranioVision — Current Development Reference Baseline vs. Legacy Artifacts

**Purpose:** Establish **Milestone 3E (M3E)** as the current corrected Attention U-Net development reference on BraTS-GLI 2024 Fold 0 and draw an explicit boundary between the corrected **v2 research pipeline** and **historical/legacy artifacts and application code**.

---

## 1. Current Corrected Development Reference: Milestone 3E (M3E)

- **Run ID:** `m3e_fold0_instancenorm_cew5_50ep` (recovered under git-ignored `outputs/m3e_kaggle_recovered/`, training commit `7db17ecb`, `93/93` files SHA-256 verified).
- **Pipeline contract (v2 research pipeline):**
  - **Patient-grouped splits (`data/splits/brats_gli_2024_5fold_patient_grouped_v1.json`):** Fold 0 = `23` train patients (`118` scans), `8` inner-val patients (`41` scans), and `8` **strictly locked** outer-test patients (`41` scans). Zero patient leakage across partitions.
  - **Canonical 5-class labels (`labels_v2.py`):** Raw integer labels preserved verbatim (`0=BG, 1=NETC, 2=SNFH, 3=ET, 4=RC`).
  - **Deterministic preprocessing & native-space restoration (`preprocessing_v2.py`):** `RAS` reorientation (axis flips/permutations only), `1.0 mm` no-resampling preservation, image-only foreground crop, per-channel z-score, symmetric divisible-by-32 padding, and exact native-space (`182×218×182`, `LAS`) restoration prior to scoring.
  - **Model & optimization:** 3D Attention U-Net (`baseline_full_instancenorm`, `23.63M` params, `InstanceNorm3d`, `dropout=0.1`), fresh init (`seed=20260401`), unweighted 4-class soft-Dice + voxel-mean weighted CE `ce_class_weights=(1,5,1,1,1)`, `AdamW(lr=1e-4, wd=1e-4)`, `CosineAnnealingLR(T_max=50)`, pragmatic dev early stopping (`patience=10, min_delta=0.002`).
- **Verified Fold 0 inner-validation performance (`best.pt` at ep 16 / 27 completed epochs, `3,186` updates; predeclared selection metric `primary_macro_4.dice_all.patient_averaged.mean`):**
  - **Macro-4 All-State:** `0.6065` | **Macro-4 Present-Ref:** `0.6847`
  - **Per-region Present-Ref Dice:** `WT 0.7984`, `SNFH 0.7835`, `RC 0.7243`, `ET 0.3976`, `TC 0.3975`, `NETC 0.0887` (`7/17` scans with nonzero spatial overlap, `368` TP voxels; `546` NETC empty-ref FP voxels across `3/24` scans; `ET` empty-ref FP `2,828`; `RC` empty-ref FP `13,254`; all-4-zero background FG `8,411`).
  - **Why M3E (not M3D or M3F) is the current reference:** M3D (unweighted CE) suffered complete `NETC` collapse (`0/17` overlap scans, Macro-4 All `0.5881`), while M3F (`ce_class_weights=(1,10,1,1,1)`) regressed across all 8 validation patients and all 6 regions on `best.pt` (Macro-4 All `0.5723`, NETC Present-Ref `0.0630`, within-scan NETC FP `12,238`, absent-scan NETC FP `10,819`). Single-seed Fold 0 evidence only; outer test remains locked.

---

## 2. Explicit Distinction From Historical / Legacy Models & Results

Older checkpoints, metrics, and notebooks created prior to the Milestone 1–2 remediation (`models/`, `data_split.json`, `src/cranovision/data/transforms.py`, `src/cranovision/training/metrics.py`, `research/validation_study.ipynb`) are **preserved for historical provenance only** and carry two documented evaluation invalidations:

1. **Patient-split leakage:** Historical `data_split.json` split longitudinal visits randomly at the scan level rather than by patient, placing different visits of the same patient across train, validation, and test sets — inflating historical test Dice.
2. **4-class `LABEL_MAP` corruption:** Legacy `LABEL_MAP = {0:0, 2:1, 3:2, 4:3}` silently left raw `1:NETC` unmapped (colliding into mapped class `1:Edema`) and mislabeled raw `4:RC` (Resection Cavity) as `"Necrotic core"`. Legacy 4-class scores are **not semantically comparable** to corrected 5-class v2 scores (`M3A–M3F`).

---

## 3. Application Pipeline Status

- **Important boundary:** The legacy clinical/demo application (`backend/`, `frontend/`, `src/cranovision/pipeline.py`, legacy `src/cranovision/inference/`, and legacy `src/cranovision/data/transforms.py`) **has NOT yet been migrated** to the corrected v2 research pipeline or M3E checkpoints.
- Do **not** cite corrected v2 research metrics (M3E) as performance of the legacy application, and do **not** treat historical leaked/4-class scores as baselines for new v2 or nnU-Net v2 experiments.
