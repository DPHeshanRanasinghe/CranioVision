# Milestone 3E vs. Milestone 3D Results Review (Fold 0 Inner Validation)

**Scope:** Read-only single-variable comparison of **M3E** (`m3e_fold0_instancenorm_cew5_50ep`, exploratory `ce_class_weights = (1, 5, 1, 1, 1)` on `1:NETC` only, unweighted soft-Dice, commit `7db17ecb`) against **M3D** (`m3d_fold0_instancenorm_50ep`, unweighted CE, commit `6245a2c6`). Both runs share identical `baseline_full_instancenorm`, fresh initialization (`seed = 20260401`), Fold 0 splits (`23/118` train, `8/41` val, **outer test locked**), `26/26` matched sampling plans, augmentation, `AdamW(lr=1e-4)`, `CosineAnnealingLR(T_max=50)`, and pragmatic dev early stopping (`patience=10, min_delta=0.002`).

- **Integrity verified pre- and post-analysis:** `93/93` M3D files and `93/93` M3E files SHA-256 verified; `164` locally resolved native prediction NIfTIs (`41` scans × `4` checkpoints) verified; `initial_comparison.json` cross-checked.
- **Training-loss comparability:** Weighted `(1,5,1,1,1)` and unweighted CE training losses optimize **different objectives**, so absolute training loss values are not directly comparable across M3D and M3E.
- **Checkpoint selection preserved:** M3E `best.pt` (epoch index `16`) and M3D `best.pt` (epoch index `15`) remain the predeclared primary comparison pair; `last.pt` checkpoints (`ep 26` and `ep 25`, early-stopped) are reported separately without retrospective re-selection.

---

## 1. Best-vs-Best & Last-vs-Last Summary (Fold 0 Inner Validation)

| Metric (8 Patients / 41 Scans) | M3D Best (`ep 15`) | M3E Best (`ep 16`) | Delta (`Best`) | M3D Last (`ep 25`) | M3E Last (`ep 26`) | Delta (`Last`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Patient-Avg Macro-4 Dice (All-State) | `0.5881` | **`0.6065`** | `+0.0185` | `0.5327` | `0.5680` | `+0.0353` |
| Patient-Avg Macro-4 Dice (Present-Ref) | `0.6764` | **`0.6847`** | `+0.0082` | `0.6540` | `0.6989` | `+0.0449` |
| **NETC Present-Ref Dice (`17` present)** | `0.0000` | **`0.0887`** | `+0.0887` | `0.0000` | `0.0907` | `+0.0907` |
| **NETC Nonzero Spatial Overlap Scans** | `0/17` | **`7/17`** | `+7` | `0/17` | `9/17` | `+9` |
| **NETC Spatial Overlap TP Voxels (`5,891` ref)** | `0` | **`368`** | `+368` | `0` | `773` | `+773` |
| NETC Disjoint Both-Present / Missed Empty | `0` / `17` | `2` / `8` | — | `0` / `17` | `4` / `4` | — |
| **NETC Empty-Ref FP Voxels (`24` absent)** | `0` (`0/24`) | `546` (`3/24`) | `+546` | `1` (`1/24`) | `256` (`6/24`) | `+255` |
| **ET** Present-Ref Dice / Empty-Ref FP Voxels | `0.3906` / `4,024` | `0.3976` / **`2,828`** | `+0.0070` / `-1,196` | `0.3780` / `24,694` | `0.4095` / `11,716` | `+0.0314` / `-12,978` |
| **RC** Present-Ref Dice / Empty-Ref FP Voxels | `0.7057` / `17,787` | `0.7243` / **`13,254`** | `+0.0186` / `-4,533` | `0.6967` / `8,218` | `0.7413` / `11,225` | `+0.0445` / `+3,007` |
| **WT** / **SNFH** Present-Ref Dice | `0.8017` / `0.7849` | `0.7984` / `0.7835` | `-0.0033` / `-0.0014` | `0.7788` / `0.7646` | `0.8239` / `0.8113` | `+0.0450` / `+0.0467` |
| ET Present-Ref Empty Predictions (`FN empty`) | `1/32` | `3/32` (`<=50` vox) | `+2` | `0/32` | `0/32` | `0` |
| Operational All-4-Zero MRI FG Voxels | `11,100` | **`8,411`** | `-2,689` | `18,403` | `9,809` | `-8,594` |

- **Patient-level (`M3E best - M3D best`, Macro-4 All):** `6/8` patients improved (`BraTS-GLI-02092: +0.0943`, `02608: +0.0215`, `02199: +0.0150`, `02247: +0.0111`, `02609: +0.0094`, `02244: +0.0055`); `2/8` had minor regressions (`BraTS-GLI-02103: -0.0047`, `BraTS-GLI-02194: -0.0045`).

---

## 2. Deterministic Matched Overlay Examples (`Reference`, `M3D best`, `M3E best`, `M3E last`)

1. **NETC recovery (`BraTS-GLI-02608-102`):** Highest M3E `best` NETC Dice among nonzero-overlap scans — M3D `best` had `0/372` TP voxels; M3E `best` recovered `102` TP voxels (Dice `0.315`), expanding to `254` TP voxels (Dice `0.308`) in M3E `last`.
2. **Persistent NETC failure (`BraTS-GLI-02609-104`):** Largest NETC reference volume (`1,119` vox) with `0` TP overlap in M3E `best` (`0` pred in M3D `best` and M3E `best`, `8` disjoint pred / `0` TP in M3E `last`; necrotic interior still painted `RC`/`ET`).
3. **NETC empty-reference FP (`BraTS-GLI-02608-105`):** Largest M3E `best` NETC FP on an absent-reference scan (`385` FP voxels in M3E `best`, shrinking to `120` in M3E `last`, `0` in M3D `best`).
4. **Largest patient-level regression (`BraTS-GLI-02103` / scan `BraTS-GLI-02103-102`):** Patient `BraTS-GLI-02103` had the largest (still minor) patient-level regression (`-0.0047` Macro-4 overall); on its worst-delta scan `BraTS-GLI-02103-102`, Macro-4 moved from `0.464` (M3D `best`) to `0.389` (M3E `best`, `ET` Dice `0.55 → 0.43`) and `0.422` (M3E `last`).

---

## 3. Limitations & Possible Next Experiments (Stopped Before Preparing Training)

- **Limitations:** `10/17` NETC-present scans still have `0` TP overlap in M3E `best` (`8` missed empty + `2` disjoint both-present: `02194-103` and `02608-103`), total NETC recall is modest (`368/5,891` = `6.2%` of ref voxels), empty-ref NETC FPs rose (`0 → 546`), tiny-ET (`<= 50` vox) empty predictions increased (`1 → 3` on `best.pt`), and results are single-seed Fold 0 inner validation only (outer test locked).
- **Possible next experiments (single-variable candidates, not yet prepared):**
  1. Region-based overlapping targets (`WT / TC / ET / RC` sigmoid BCE+Dice, deriving `NETC = TC \ ET`) to test whether removing direct `NETC ↔ RC/ET` softmax competition improves necrotic-core overlap.
  2. Single-variable NETC weight sensitivity check (e.g., `w_NETC = 10` vs `5`) or Dice-term absent-class masking.
  3. Late-epoch regularization / EMA evaluation to investigate the repeated `ET` absent-ref FP rebound between `best.pt` and `last.pt`.
