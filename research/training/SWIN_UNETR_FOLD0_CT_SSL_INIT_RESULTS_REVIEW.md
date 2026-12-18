# CranioVision — Controlled CT-to-MRI Self-Supervised Encoder Transfer Results Review (Read-Only)

**Date:** December 2026  
**Experiment Label:** **CT-to-MRI encoder transfer with declared 1-to-4-channel patch-kernel adaptation** (`model_swinvit.pt`, `repeat/4`, bias unchanged; `8,063,154 / 62,192,039` params = `12.965%` initialized).  
**Scope:** Strictly read-only review from saved artifacts under ignored `outputs/swin_unetr_ct_ssl_kaggle_recovered/` and frozen scratch reference `outputs/swin_unetr_latest_review/` (**zero training, zero optimizer updates, zero inference reruns, outer test strictly locked**).  
**Primary Reference Decision:** **Preserve fresh-weight scratch SwinUNETR (displayed ep `28` / `3,304` updates, ordinary single-view Macro-4 All-State Dice `0.6581058633`) as the current SwinUNETR Fold 0 reference.** CT-to-MRI encoder transfer produced mixed regional tradeoffs with lower Macro-4 All-State (`0.645512`) and Present-Reference Dice (`0.749732`), despite lower Penalized HD95 (`56.32 → 48.75 mm`) and a `90.8%` reduction in RC empty-reference false-positive voxels (`44,495 → 4,072`).

---

## 1. Run Provenance, Artifact Integrity & Sampling-Plan Parity

| Field | Verified Value |
|---|---|
| **Kaggle Source** | `dpheshanranasinghe/craniovision-controlled-ct-to-mri-self-supervise` (**ID `152945796`**, **Version `1`**, `COMPLETE`, `NvidiaTeslaT4`) |
| **Source Code Commit** | `3b73c271aab7866b16333212e96e8a5756f0f64d` (`monai==1.5.2`, `seed=20260501`, ordinary single-view inference) |
| **Upstream Encoder Artifact** | Official `model_swinvit.pt` (`Project-MONAI/MONAI-extra-test-data`, release `0.8.1`, asset ID `66378902`, `411,162,269` B, SHA-256 `1cf19eca3ed0472daf33dedd2f095b118db16edac0fc53d9e878f328ca68c988`) |
| **Saved JSON Reports** | `10/10` reports match `report_hashes.json` SHA-256 bit-for-bit before and after selective artifact recovery |
| **Recovered Checkpoints** | `best.pt` (0-based ep `31` / displayed ep `32`, `3,776` updates, weights SHA-256 `7584af68...992`) and `last.pt` (0-based ep `41` / displayed ep `42`, `4,956` updates, weights SHA-256 `5e5aea1c...3c1`) — both `159` tensors finite, distinct, and matching eval reports; `initialization_mode = ct_ssl_swinvit_encoder_transfer_1to4_avg` |
| **Recovered Predictions** | `82/82` native NIfTI predictions (`41` best + `41` last) verified: SHA-256 hashed, exact native MRI shape & affine (`atol=1e-4`), integer labels in `{0, 1, 2, 3, 4}`, independently recomputed per-case Macro-4 Dice matches eval JSONs (`max abs diff = 0.00e+00`) |
| **Training Horizon & Wall Time** | Stopped early at **displayed epoch `42`** after **`4,956` optimizer updates** and **`21,955.8 s` (`6.10 hours`)** (no qualifying `> 0.002` improvement for `5/5` consecutive val checks after ep `32`; fresh run `resumed_from = None`). Scratch reference stopped at ep `38` / `4,484` updates / `5.60 hours` |
| **Sampling-Plan Parity** | **All `38/38` shared epochs (`0..37`) have exact matching `sampling_plan_sha256`** (`0` mismatches vs. scratch baseline) |

---

## 2. Headline, Per-Region & Paired Patient Comparisons (Fold 0 Inner Val: 8 Groups / 41 Scans)

### 2.1 Headline Macro-4 Metrics (Best and Last Checkpoints Reported Separately)

| Checkpoint (Ordinary 1-View Inference) | Epoch (1-based) | Updates | Macro-4 All-State | Macro-4 Present-Ref | Defined-Only HD95 | Penalized HD95 (`337 mm`) | RC Empty-Ref FPs | All-4-Zero MRI FG |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Scratch Best (Reference)** | **28** | **3,304** | **`0.658106`** | **`0.756493`** | **`7.966 mm`** | `56.322 mm` | `44,495v` (`5/5`) | `112v` |
| **CT-SSL Best** | **32** | **3,776** | `0.645512` (`-0.0126`) | `0.749732` (`-0.0068`) | `8.356 mm` (`+0.39`) | **`48.748 mm` (`-7.57`)** | **`4,072v` (`4/5`)** | `339v` |
| *Scratch Last (Reported Separately)* | *38* | *4,484* | *`0.649192`* | *`0.754947`* | *`8.818 mm`* | *`50.404 mm`* | *`5,239v` (`4/5`)* | *`294v`* |
| *CT-SSL Last (Reported Separately)* | *42* | *4,956* | *`0.634762`* | *`0.748056`* | *`9.184 mm`* | *`53.673 mm`* | *`6,750v` (`5/5`)* | *`353v`* |

### 2.2 Per-Region Comparison (Scratch Best Ep 28 → CT-SSL Best Ep 32)

| Region | All-State Dice (Δ) | Present-Ref Dice (Δ) | Defined-Only HD95 `[sc/pt; excl. FN, FP]` | Penalized HD95 `337 mm` (Δ) |
|---|---|---|---|---|
| **ET** | `0.5088 → 0.4952` (`-0.0136`) | `0.4389 → 0.4502` (`+0.0113`) | `21.86 [30/8p; FN=2, FP=5] → 18.88 mm [32/8p; FN=0, FP=6]` | `83.26 → 73.15 mm` (`-10.11`) |
| **TC** | `0.5066 → 0.4868` (`-0.0198`) | `0.4366 → 0.4418` (`+0.0052`) | `22.03 [30/8p; FN=2, FP=5] → 19.09 mm [32/8p; FN=0, FP=6]` | `83.44 → 73.37 mm` (`-10.07`) |
| **WT** | `0.8902 → 0.8882` (`-0.0020`) | `0.8902 → 0.8882` (`-0.0020`) | `5.29 [41/8p; FN=0, FP=0] → 5.46 mm [41/8p; FN=0, FP=0]` | `5.29 → 5.46 mm` (`+0.17`) |
| **RC** | `0.7269 → 0.7119` (`-0.0150`) | `0.8374 → 0.7778` (`-0.0596`) | `6.49 [36/7p; FN=0, FP=5] → 6.73 mm [36/7p; FN=0, FP=4]` | `53.30 → 43.01 mm` (`-10.29`) |
| **NETC** | `0.6795 → 0.5073` (`-0.1722`) | **`0.3090 → 0.2708` (`-0.0382`)** | `9.87 [13/4p; FN=4, FP=3] → 12.37 mm [17/4p; FN=0, FP=10]` | `46.12 → 81.37 mm` (`+35.25`) |
| **SNFH** | `0.8790 → 0.8773` (`-0.0017`) | `0.8790 → 0.8773` (`-0.0017`) | `5.00 [41/8p; FN=0, FP=0] → 5.28 mm [41/8p; FN=0, FP=0]` | `5.00 → 5.28 mm` (`+0.28`) |

- **Detection / miss counts (Best):** ET overlap/disjoint/FN shifted `26/4/2 → 27/5/0` (eliminating both empty-pred ET misses on `02244`, while adding `4` ET FP voxels on empty-ET `02247-104`); NETC shifted `13/0/4 → 16/1/0`.

### 2.3 Paired Patient-Level Comparison (Best Checkpoints: `3` Improved vs. `5` Regressed)

| Patient ID | Scans | Macro-4 All (Scratch → CT-SSL, Δ) | Macro-4 Pres-Ref (Scratch → CT-SSL, Δ) | ET FN | NETC FN |
|---|---:|---:|---:|---:|---:|
| `BraTS-GLI-02092` | 5 | `0.8747 → 0.8485` (`-0.0262`) | `0.8648 → 0.8377` (`-0.0271`) | `0 → 0` | `0 → 0` |
| `BraTS-GLI-02103` | 7 | `0.5546 → 0.5073` (`-0.0472`) | `0.5760 → 0.5265` (`-0.0494`) | `0 → 0` | `0 → 0` |
| `BraTS-GLI-02194` | 8 | `0.7825 → 0.7790` (`-0.0035`) | `0.7825 → 0.7790` (`-0.0035`) | `0 → 0` | `4 → 0` |
| `BraTS-GLI-02199` | 4 | `0.4399 → 0.4379` (`-0.0020`) | `0.7752 → 0.7699` (`-0.0053`) | `0 → 0` | `0 → 0` |
| `BraTS-GLI-02244` | 4 | `0.4603 → 0.5051` (**`+0.0449`**) | `0.5748 → 0.6203` (`+0.0455`) | `2 → 0` | `0 → 0` |
| `BraTS-GLI-02247` | 4 | `0.5815 → 0.4423` (**`-0.1392`**) | `0.6812 → 0.6576` (`-0.0236`) | `0 → 0` | `0 → 0` |
| `BraTS-GLI-02608` | 5 | `0.8935 → 0.9054` (`+0.0119`) | `0.8935 → 0.9054` (`+0.0119`) | `0 → 0` | `0 → 0` |
| `BraTS-GLI-02609` | 4 | `0.6780 → 0.7386` (**`+0.0607`**) | `0.9040 → 0.9015` (`-0.0025`) | `0 → 0` | `0 → 0` |

---

## 3. Diagnostic Findings: NETC False-Positive Expansion, RC FP Drop & `02247-104`

1. **Why NETC overlap rose (`13/17 → 16/17`) while NETC Present-Ref Dice fell (`0.3090 → 0.2708`):**
   - **Present-reference NETC over-prediction (`17` scans):** Total predicted NETC volume jumped `6,564 → 10,472` voxels (`+59.5%`), gaining only `+176` true-positive voxels (`1,574 → 1,750`) while **within-scan false positives surged `+3,732` voxels (`4,990 → 8,722`, `+74.8%`)**. Of the `5,275` newly added CT-only within-scan NETC FP voxels, **`3,932` (`74.5%`) fell on reference `SNFH`**, `1,062` (`20.1%`) on `ET`, `238` (`4.5%`) on `RC`, and `43` (`0.8%`) on `BG`. Heavy over-prediction reduced Dice on previously high-scoring scans (e.g., `02103-100`: `0.6299 → 0.4392`; `02103-104`: `0.4714 → 0.2515`; `02608-101`: `0.3916 → 0.2258`, `+1,171` FP voxels; `02608-102`: `0.5063 → 0.3555`).
   - **Empty-reference NETC false-positive surge (`24` scans):** Empty-reference NETC FP scans jumped **`3 → 10`** (specificity `0.8750 → 0.5833`), and FP voxels grew **39× (`59 → 2,303`, `+2,244v`)**, driving NETC All-State Dice down `0.6795 → 0.5073` and Penalized HD95 up `+35.25 mm`. Of the `2,248` newly added empty-ref NETC FP voxels, **`1,526` (`67.9%`) fell on reference `RC`** (led by `BraTS-GLI-02608-105`: `2 → 1,641v`, with `1,387v` on `RC` along the cavity rim), `477` (`21.2%`) on `SNFH`, `239` (`10.6%`) on `ET`, and `6` (`0.3%`) on `BG`.
2. **RC empty-reference FP reduction (`44,495 → 4,072` voxels, `-90.8%`) vs. RC Present-Ref tradeoff:**
   - Every single empty-RC scan dropped sharply (`02609-101`: `6,135 → 0v` becoming `both_empty`, lifting RC specificity `0/5 → 1/5` and driving the top scan gain `+0.2453`; `02609-102`: `9,313 → 62v`; `02609-103`: `12,243 → 416v`; `02609-104`: `12,080 → 2,997v`; `02103-105`: `4,724 → 597v`). However, present-reference RC Dice fell `0.8374 → 0.7778` (`-0.0596`), contributing to the Present-Ref Macro-4 decline.
3. **Largest scan-level regression (`BraTS-GLI-02247-104`, `0.9469 → 0.4338`, `-0.5130`):**
   - CT-SSL introduced `4` ET voxels on reference `BG` (`[37,112,116]`, `[38,112,117]`, `[40,111,117]`, `[40,111,118]`) on an ET-empty scan, flipping both `ET` (`1→0`) and `TC` (`1→0`) for a `-0.015625` pure binary shift on cohort Macro-4 All-State.
4. **Matched native overlays** (generated under ignored `outputs/swin_unetr_ct_ssl_results_review/figures/` and visually verified): `02608-101` (present-ref NETC FP expansion), `02608-105` (empty-ref NETC FP on cavity rim), `02609-101` (full RC empty-ref FP clearance), and `02247-104` (4-voxel ET flip with 45×45 zoom).

---

## 4. Retained Provenance Qualifications & Scientific Scope

- **Partial CT-to-MRI encoder transfer only:** Only `8,063,154` of `62,192,039` parameters (`12.965%`, `swinViT.*`) were initialized from CT self-supervised `model_swinvit.pt` (`repeat/4` patch kernel adaptation, bias unchanged); `54,128,885` parameters (`87.035%`) remained freshly initialized from seed `20260501`. **Not fully pretrained.**
- **License & cohort-overlap boundary:** Both MONAI repositories carry Apache-2.0 licenses, with no asset-specific model card or separate weight-license statement supplied. Pretraining used ~`5,050` CT volumes (`5,019` manifest entries, `0` BraTS IDs matched), but CT paths and BraTS MRI base IDs lack a common patient-identity mapping and exact checkpoint training membership is unattested. **Not certified leakage-free or patient-overlap verified.**
- **Dataset & split scope:** Single-seed (`20260501`) Fold 0 inner-validation comparison (`8` groups / `41` scans; outer test `8` groups / `41` scans **STRICTLY LOCKED**). `200/200` BraTS case IDs match official training metadata (`syn64735496`), while voxel-level equivalence to the corrected official `v2` archive remains unverified.
