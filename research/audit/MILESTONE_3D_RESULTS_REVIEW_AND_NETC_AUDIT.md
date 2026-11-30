# Milestone 3D Results Review & Fold 0 Training-Only NETC Signal Audit

**Scope & Guardrails (Strictly Read-Only Analysis):**
- **Experiment audited:** `m3d_fold0_instancenorm_50ep` (training commit `6245a2c6253162f42b7c8ba81d6acdad3b388ecd`, `baseline_full_instancenorm`, max 50 epochs / `T_max = 50`, pragmatic early stopping `patience = 10`, `min_delta = 0.002`).
- **Comparator:** Recovered M3C `best.pt` (`m3c_fold0_instancenorm_ablation`, 10 epochs / `T_max = 10`, commit `27bff8e2e5dee2482ff9729149254847cdcee8c7`).
- **Strict constraints upheld:** Zero training, zero checkpoint/weight modification, zero threshold tuning, zero prediction masking, and **outer-test patients remain strictly locked**. All validation results are Fold 0 inner validation (`8` patients / `41` scans); all NETC exposure and gradient audits use **Fold 0 training data only** (`23` patients / `118` scans).
- **Artifact integrity:** All `93/93` recovered M3D files and `51/51` recovered M3C files matched their recorded SHA-256 hashes and byte sizes both **before** and **after** analysis. All `123` locally resolved native validation prediction NIfTIs (`41` scans × `3` checkpoints) were verified on disk.

---

## 1. Checkpoint Identities & Three-Way Validation Comparison (M3C Best vs. M3D Best vs. M3D Last)

M3D completed **26 epochs / 3,068 updates** (`13,570.78 s` ≈ `3.77 h` on Kaggle Tesla T4) before stopping cleanly via early stopping (`no improvement > min_delta=0.002 for 10/10 consecutive validation checks after epoch index 15`).

| Metric (Fold 0 Inner Validation; 8 Patients / 41 Scans) | M3C Best (`ep 9 / 10`) | M3D Best (`ep 15 / 26`) | M3D Last (`ep 25 / 26`) | Delta (`M3D Best - M3C`) | Delta (`M3D Last - M3D Best`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Patient-Avg Macro-4 Dice (All-State) | `0.504871` | **`0.588051`** | `0.532657` | `+0.083180` | `-0.055394` |
| Patient-Avg Macro-4 Dice (Present-Ref) | `0.601778` | **`0.676450`** | `0.653988` | `+0.074671` | `-0.022462` |
| Patient-Avg Defined HD95 (mm) | `38.00` | **`23.34`** | `26.90` | `-14.66` | `+3.56` |
| **WT** Present-Ref Dice (`41/41` present) | `0.7021` | **`0.8017`** | `0.7788` | `+0.0996` | `-0.0229` |
| **SNFH** Present-Ref Dice (`41/41` present) | `0.6836` | **`0.7849`** | `0.7646` | `+0.1013` | `-0.0203` |
| **RC** Present-Ref Dice (`36/41` present) | `0.6247` | **`0.7057`** | `0.6967` | `+0.0810` | `-0.0090` |
| **ET** Present-Ref Dice (`32/41` present) | `0.3586` | **`0.3906`** | `0.3780` | `+0.0320` | `-0.0126` |
| **TC** Present-Ref Dice (`32/41` present) | `0.3609` | **`0.3923`** | `0.3784` | `+0.0314` | `-0.0139` |
| **NETC Present-Ref Dice (`17/41` present)** | **`0.0000`** | **`0.0000`** | **`0.0000`** | `0.0000` | `0.0000` |
| **NETC Spatial Overlap TP Voxels / Missed Present Scans** | `0` / `17/17` | `0` / `17/17` | `0` / `17/17` | `0` | `0` |
| **NETC All-State Dice (Empty-Case Inflated — NOT Segmentation)** | `0.4848` | `0.6348` | `0.6170` | `+0.1500` | `-0.0179` |
| ET Empty-Ref FP Voxels (FP Scans / Absent Scans) | `20,660` (`8/9`) | **`4,024` (`6/9`)** | `24,694` (`9/9`) | `-16,636` | `+20,670` |
| ET Present-Ref Empty Predictions (`FN empty pred`) | `0/32` | **`1/32`** (`02244-103`) | `0/32` | `+1` | `-1` |
| RC Empty-Ref FP Voxels (FP Scans / Absent Scans) | `21,074` (`5/5`) | `17,787` (`5/5`) | **`8,218` (`5/5`)** | `-3,287` | `-9,569` |
| NETC Empty-Ref FP Voxels (FP Scans / Absent Scans) | `2,488` (`5/24`) | `0` (`0/24`) | `1` (`1/24`) | `-2,488` | `+1` |
| Operational All-4-Zero MRI FG Voxels (`Affected Scans`) | `29,483` (`36/41`) | **`11,100` (`32/41`)** | `18,403` (`33/41`) | `-18,383` | `+7,303` |

> **Critical NETC Reporting Guardrail:** M3D `best`'s all-state NETC Dice (`0.6348`, flat from epoch index 5 onward) reflects **zero NETC segmentation ability** — it arises strictly because `24/41` validation scans have `NETC ref = 0` and receive `1.0` for predicting empty, while all `17/17` NETC-present scans (`5,891` total reference voxels) have **`0` predicted voxels and `0` TP overlap voxels** (`present-ref Dice = 0.0000`).
>
> **Operational Mask Qualification:** The all-four-zero MRI mask `(t1n==0) & (t1c==0) & (t2w==0) & (t2f==0)` is an operational input-value mask, not a clinically verified brain mask.

### Patient-Level & Deterministic Example Highlights
- **All 8/8 Fold 0 validation patients improved** in Macro-4 All-State and Present-Ref Dice from M3C `best` to M3D `best` (`+0.021` to `+0.257` All-State; `+0.021` to `+0.123` Present-Ref). Between M3D `best` (ep 15) and M3D `last` (ep 25), `6/8` patients regressed in All-State Macro-4, driven primarily by a `6.1×` rebound in `ET` empty-reference FP voxels (`4,024 → 24,694`, specificity `3/9 → 0/9`; e.g., `BraTS-GLI-02092` dropped `-0.201` All-State while staying flat at `-0.0005` Present-Ref).
- **Deterministic overlay examples reviewed (6 unique scans across 7 failure slots):**
  1. **NETC failures (`largest` = `BraTS-GLI-02609-104`, `1,119` ref vox; `median` = `BraTS-GLI-02103-100`, `255` ref vox):** Visually, M3D `best` segments the surrounding edema/enhancing ring well (`ET Dice 0.89` and `0.83`), but labels the necrotic interior predominantly as **`RC` (purple)** or **`ET` (red)** instead of `NETC` (cyan).
  2. **New empty ET prediction (`BraTS-GLI-02244-103`, `42` ref ET voxels):** None of the three checkpoints detected this tiny `42`-voxel ET margin (`TP = 0` in M3C `best`, M3D `best`, and M3D `last`); M3C predicted `1` disjoint ET voxel and M3D `last` predicted `118` disjoint ET voxels, while M3D `best` predicted `0` and improved scan Macro-4 (`0.434 → 0.458`).
  3. **ET / RC absent-reference FPs (`BraTS-GLI-02199-101`, `ET` FP `10,507 → 3,025 → 9,322`; `BraTS-GLI-02103-105`, `RC` FP `3,206 → 8,446 → 3,286`):** M3D `best` substantially cut ET FPs on `02199-101` before M3D `last` regressed; on `02103-105`, M3D `best` over-predicted `RC` along superior cortical CSF spaces.
  4. **Previously severe background-error cases (`BraTS-GLI-02199-102`, `Zero4: 7,530 → 860 → 1,196`; `BraTS-GLI-02199-101`, `Zero4: 6,064 → 3,738 → 9,098`):** M3D `best` reduced operational all-four-zero FG predictions sharply on `02199-102` (`-88.6%`), while M3D `last` partially regressed on both scans.

---

## 2. Measured Findings: Fold 0 Training-Only NETC Exposure & Class-1 Signal Audit

All measurements below use **Fold 0 training data only** (`23` patients / `118` scans; validation & outer test excluded).

### 2.1 Training Prevalence, Volume Distribution & Exact 26-Epoch Patch Exposure
- **Prevalence & volume (`118` train scans, `0` deterministic preprocessing crop-loss voxels):**
  - `NETC` is present in **`47/118` scans (`39.83%`)** and **`14/23` patients (`60.87%`)**, totaling **`163,557` voxels (`1.644%` of foreground voxels)** — compared to `SNFH` (`67.474%`, `118/118` scans), `RC` (`19.606%`, `100/118`), and `ET` (`11.276%`, `93/118`).
  - Among the `47` NETC-present training scans, volumes are strongly right-skewed: `min = 1`, `p25 = 39.5`, `median = 166`, `mean = 3,479.9`, `p75 = 1,630.5`, `max = 36,917`; **`27/47` (`57.4%`)** fall at or below the tiny-lesion threshold (`500` voxels).
- **Exact M3D patient-balanced sampling-plan replay (`26/26` epochs exact `sampling_plan_sha256` match; `3,068` total patches):**
  - Patient-balanced sampling drew a NETC-present scan on **`1,211 / 3,068` (`39.47%`)** updates (matching unweighted `39.83%` closely; per-patient draws ranged evenly from `130` to `137`).
  - **Requested `target_class` vs. actual retained NETC:**
    - `requested_target_class == 1` (`1:NETC`): **`234 / 3,068` (`7.63%`)** patches (vs. `SNFH: 744`, `RC: 620`, `ET: 460`, `random: 1,010`).
    - **Crop & augmentation survival for targeted NETC:** **`234/234` (`100.0%`)** survived cropping AND **`234/234` (`100.0%`)** survived spatial augmentation — including **`129/129`** tiny NETC targets and **`24/24`** tiny NETC targets subjected to `small_affine` (mean post-aug volume retention ratio **`0.9997`**).
    - **Incidental NETC capture:** Another `955` non-NETC-targeted / random patches captured NETC pre-augmentation (`954/955` survived augmentation; `1` incidental patch lost under `small_affine`).
    - **Final patch exposure:** **`1,188 / 3,068` (`38.72%`)** of actual M3D training patches contained NETC after augmentation (`1,880 / 3,068` = `61.28%` absent).
  - **Voxel share inside NETC-containing `128³` (`2,097,152`-voxel) final patches (`n = 1,188`):** `median = 260` voxels (**`0.0124%`** of the patch), `mean = 4,057.6` voxels (**`0.1935%`** of the patch).

### 2.2 End-to-End Class-1 Forward, Loss & Read-Only Gradient Trace (Fold 0 Train Fixtures)
Verified `class 1` preserves exact voxel counts from raw NIfTI → `preprocessing_v2` → `sample_patch_v2` → `collate_train_batch_v2` → 5-channel `AttentionUNetV2` logits → `SoftmaxDiceCELossV2` → `argmax` (zero weight/buffer mutation verified). Bounded read-only trace across 3 NETC-present train patches (`large = 36,917` vox `02520-101`, `median = 166` vox `02129-105`, `small = 34` vox `02062-105`) and 3 NETC-absent train patches (`02062-100/101/102`):

| Model State | Fixture (`NETC vox`) | Mean Logit Margin (`z_1 - max z_other`) on True NETC | True NETC Argmax Winners | `sum(p_1)` over `128³` Patch | `Dice_1` Loss | `dL_CE / d(bias[1])` | `dL_Dice / d(bias[1])` | `dL_Tot / d(bias[1])` | `||dL_CE/dW_1||_2` vs `||dL_Dice/dW_1||_2` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Fresh Init (`ep 0`) | `present_large` (`36,917`) | `-0.013` | `NETC: 18,941`, `RC: 8,182`, `SNFH: 4,403`, `ET: 4,256` | `483,081` | `0.9577` | **`+0.212747`** | `+0.003539` | **`+0.216286`** | `0.3397` vs `0.0111` |
| Fresh Init (`ep 0`) | `present_median` (`166`) | `-0.725` | `RC: 54`, `SNFH: 46`, `NETC: 45` | `483,001` | `0.9998` | **`+0.230234`** | `+0.001240` | **`+0.231473`** | `0.3709` vs `0.0072` |
| Fresh Init (`ep 0`) | `absent` (mean of 3) | n/a | n/a | `483,168` | `1.0000` | **`+0.230392`** | `+0.000281` | **`+0.230673`** | `0.3675` vs `0.0028` |
| **M3D Best (`ep 15`)** | `present_large` (`36,917`) | **`-2.345`** (`max -0.203`) | **`RC: 28,023`, `ET: 7,022`, `NETC: 0`** | `56,514` | `0.9349` | **`+0.009344`** | `-0.000347` | **`+0.008997`** | `0.1042` vs `0.0584` |
| **M3D Best (`ep 15`)** | `present_median` (`166`) | **`-3.965`** (`max -1.277`) | **`ET: 164`, `BG: 2`, `NETC: 0`** | `62,224` | `0.9998` | **`+0.029592`** | `-0.000340` | **`+0.029251`** | `0.0600` vs `0.0133` |
| **M3D Best (`ep 15`)** | `present_small` (`34`) | **`-10.805`** (`max -9.529`) | **`ET: 34/34`, `NETC: 0`** | `65,340` | `1.0000` | **`+0.031140`** | `-0.002525` | **`+0.028615`** | `0.0629` vs `0.0096` |
| **M3D Best (`ep 15`)** | `absent` (mean of 3) | n/a | n/a | `68,131` | `1.0000` | **`+0.032487`** | `-0.001638` | **`+0.030850`** | `0.0654` vs `0.0060` |
| **M3D Last (`ep 25`)** | `present_large` (`36,917`) | **`-2.494`** (`max +0.098`) | **`RC: 29,601`, `ET: 6,519`, `NETC: 6`** | `25,117` | `0.9090` | `-0.005627` | `-0.007275` | **`-0.012902`** | `0.1038` vs `0.0964` |
| **M3D Last (`ep 25`)** | `present_median` (`166`) | **`-5.584`** (`max -2.853`) | **`ET: 111`, `RC: 55`, `NETC: 0`** | `21,721` | `0.9999` | **`+0.010278`** | `-0.000122` | **`+0.010157`** | `0.0231` vs `0.0065` |
| **M3D Last (`ep 25`)** | `absent` (mean of 3) | n/a | n/a | `23,296` | `1.0000` | **`+0.011109`** | `-0.000607` | **`+0.010502`** | `0.0246` vs `0.0038` |

*(Sign convention: under gradient descent, positive `dL/d(bias[1]) > 0` pushes `bias[1]` downward, suppressing class 1; negative `< 0` pushes `bias[1]` upward.)*

---

## 3. Separation of Measured Findings vs. Hypotheses & Unresolved Questions

### Directly Measured Facts
1. **Not a label-pipeline, crop, or augmentation bug:** Class-1 labels survive preprocessing (`0` crop loss across 118 scans), cropping (`100%` survival on targeted NETC), and spatial augmentation (`100%` survival on `234/234` targeted NETC patches; `38.72%` of all 3,068 training patches retain NETC).
2. **Not an absent-patch Laplace-smoothing gradient explosion:** Across all measured checkpoints (`ep 0`, `ep 15`, `ep 25`), `sum(p_1)` remains `21,721 – 483,470` (nowhere near `smooth_dr = 1e-5`), so the analytical absent-patch soft-Dice derivative `dL_dice_1 / d(sum p_1)` is effectively `0` (`< 1e-13`).
3. **Measured gradient asymmetry favoring suppression of class 1:** Because `NETC` accounts for only `0.0124%` (median) of a `128³` NETC-containing patch and `0%` of the `61.28%` absent patches, unweighted voxel-averaged **CE** produces a strongly positive (suppressive) `dL_ce / d(bias[1])` across **every** tested patch at ep 0 (`+0.213` to `+0.231`) and ep 15 (`+0.0093` to `+0.0328`) — even on the training set's own largest `36,917`-voxel NETC scan — while `Dice_1` gradients remain `5×–55×` smaller (`w1_L2_dice` vs. `w1_L2_ce`) because `sum(p_1) ≈ 22k–483k` swamps small/median NETC intersections in the soft-Dice denominator.
4. **Measured class absorption:** Even on the training set itself, M3D `best` assigns `95%–100%` of true NETC voxels to **`RC`** (for large NETC) or **`ET`** (for median/small NETC), with mean class-1 logit margins of `-2.35` to `-10.81`.

### Hypotheses & Unresolved Questions (Not Yet Proven Causally)
- **Hypothesis 1 (Primary):** Unweighted CE suppression during early epochs (`ep 0–5`), combined with weak soft-Dice recovery gradients on small/median NETC patches, drives `class 1` logits below `ET`/`RC` before NETC-specific features can separate from `RC`/`ET` under the 5-class softmax objective.
- **Hypothesis 2 (Competing/Complementary):** Multi-modality MRI contrast ambiguity between necrotic core (`NETC`) and resection cavity (`RC`) / enhancing core (`ET`) on post-treatment scans may limit pure 5-class softmax separability even after CE reweighting.
- **Unresolved questions:**
  1. Why did `ET` empty-reference FPs drop to `4,024` at ep 15 (`3/9` specificity) and then rebound `6×` to `24,694` (`0/9` specificity) by ep 25 while training CE kept falling (`0.166 → 0.066`)? (Likely overfitting / late-epoch calibration drift on small `23`-patient cohort, not yet tested causally.)
  2. Would moderate NETC-only CE class weighting recover nonzero spatial overlap on Fold 0 validation NETC without inflating empty-reference NETC/ET/RC FPs?

---

## 4. Proposed Next Controlled Experiment (Milestone 3E — Single-Variable Loss Weighting Test)

**Do NOT bundle architecture, sampling, augmentation, LR, or region-target changes.** Change **one variable only**:

- **Controlled variable changed:** Set **`ce_class_weights = (1.0, 5.0, 1.0, 1.0, 1.0)`** (`5×` CE weight on `1:NETC` only; `BG, SNFH, ET, RC` remain `1.0`) in `DiceCELossConfigV2`, natively supported by `SoftmaxDiceCELossV2` and checkpoint compatibility metadata. *(Note: `5.0` is an exploratory, conservatively bounded starting weight — not a tuned or validated optimum — chosen to counter measured CE suppression on NETC-present patches without destabilizing `ET`/`RC`.)*
- **Fixed comparator:** M3D (`m3d_fold0_instancenorm_50ep`, `ce_class_weights = None`).
- **Held strictly identical to M3D:** Fresh `baseline_full_instancenorm` weights (`seed = 20260401`, identical initial conv weights), Fold 0 manifest (`23/118` train, `8/41` val, outer test locked), `128³` patches, `batch_size = 1`, `AMP`, `AdamW(lr=1e-4, wd=1e-4)`, `CosineAnnealingLR(T_max=50, eta_min=1e-6)`, identical patient-balanced sampling (`sampling_plan_sha256` matched), identical augmentation, identical unweighted 4-class soft-Dice (`dice_weight=1.0, ce_weight=1.0`), and identical sliding-window inference.
- **Early-stopping protocol:** Same pragmatic development rule as M3D (`max_epochs = 50`, `patience = 10` validation checks, `min_delta = 0.002` on patient-averaged Macro-4 All-State Dice, decoupled highest-score `best.pt` saving).
- **Compute estimate (Kaggle Tesla T4, from M3D empirical `491 s/epoch` warm wall time + `1,117 s` cold epoch 0):**
  - If early-stopped around epoch 25–30: **`~3.6–4.3 h`** (fits easily in one Kaggle GPU session).
  - Full 50-epoch worst case: **`~7.0 h`** (fits within Kaggle's 12 h limit, with validated epoch-boundary resume).
- **Predeclared evaluation criteria (continuous comparisons, not pass/fail clinical standards):**
  1. **NETC spatial recovery (present-reference only, never all-state empty-case Dice):** Report `NETC` patient-averaged present-reference Dice, total spatial overlap TP voxels across the `17` NETC-present scans, number of scans with `TP > 0`, and missed-reference scan count (baseline M3D: `0.0000`, `0` TP voxels, `0/17` scans).
  2. **False-positive & background guardrails:** Track empty-reference FP voxels & specificity for `NETC` (M3D `best`: `0` / `24/24`), `ET` (`4,024` / `3/9`), and `RC` (`17,787` / `0/5`), plus operational all-four-zero MRI FG voxels (`11,100`). Flag regression if NETC recovery comes at the cost of large empty-reference NETC FP expansion or Macro-4 Present-Ref degradation (`M3D best = 0.6764`).
  3. **Follow-up branching:** Only if moderate single-variable `ce_class_weights` fails to recover nonzero NETC spatial overlap (or causes unacceptable FP trade-offs) should a separate controlled follow-up test **region-based targets (`WT/TC/ET/RC` sigmoid BCE+Dice)** or **Dice-term absent-class masking / weighting**.
