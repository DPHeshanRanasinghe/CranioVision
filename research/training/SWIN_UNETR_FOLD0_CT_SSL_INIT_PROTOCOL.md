# CranioVision — Controlled CT-to-MRI Self-Supervised Encoder Transfer Protocol for SwinUNETR Fold 0

**Experiment Label:** **CT-to-MRI encoder transfer with declared 1-to-4-channel patch-kernel adaptation**  
**Status:** Prepared & CPU-verified — **GPU preflight and GPU training disabled by default (`RUN_PREFLIGHT = False`, `RUN_TRAINING = False`); NOT launched.**  
**Hypothesis Boundary:** **Improvement is a hypothesis, not an expected result.** Pretraining on CT volumes may help, hurt, or leave post-treatment glioma MRI segmentation unchanged. The frozen fresh-weight SwinUNETR Fold 0 baseline (displayed epoch `28` / `3,304` updates, ordinary single-view inference, Macro-4 All-State Dice **`0.6581058633`**) remains the current SwinUNETR reference.

---

## 1. Controlled Single-Variable Design (vs. Frozen Scratch Reference)

| Dimension | Scratch Baseline Reference (`9f86df40`) | This Experiment (`swin_unetr_fold0_ct_ssl_enc_init_50ep`) |
|---|---|---|
| **Transformer Encoder (`swinViT.*`)** | Fresh random init (`seed=20260501`) | **Audited `model_swinvit.pt` (`126` state tensors; `8,063,154` / `62,192,039` params = `12.965%`) with `1→4` channel adaptation `weight_1ch.repeat(1, 4, 1, 1, 1) / 4.0` and bias copied unchanged** |
| **Non-Encoder Branches (CNN, Bottleneck, Decoder, Output)** | Fresh random init (`seed=20260501`, `33` state tensors, `54,128,885` params) | **Bit-for-bit identical to fresh `seed=20260501` initialization (`87.035%` freshly initialized — NOT fully pretrained)** |
| **Architecture & Pin** | `monai==1.5.2`, `SwinUNETR(feature_size=48, use_v2=False, use_checkpoint=True)` (`62,192,039` params) | **Identical** |
| **Dataset & Fold 0 Split** | 200-case subset; `23` grps/`118` train, `8` grps/`41` inner val, `8` grps/`41` **locked outer test** | **Identical (outer test strictly locked)** |
| **Preprocessing, Sampling & Augmentation** | `DEFAULT_PREPROCESS_CONFIG_V2`, `PatientBalancedScanSamplerV2` (`seed=20260501`, `118` scans/ep), `128³` patching (`fg_prob=0.67`), `DEFAULT_AUGMENTATION_CONFIG_V2` | **Identical (epoch-by-epoch `sampling_plan_sha256` parity verified against scratch run)** |
| **Loss, Optimizer, Schedule & AMP** | Unweighted 5-class `SoftmaxDiceCELossV2`; fresh `AdamW(lr=1e-4, wd=1e-4)`, `grad_clip=1.0`, fresh `CosineAnnealingLR(T_max=50, eta_min=1e-6)`, fresh `GradScaler` (`AMP`) | **Identical (fresh optimizer/scheduler/scaler; upstream SSL `epoch` and `optimizer` explicitly ignored)** |
| **Horizon, Validation & Selection** | Max `50` epochs (`5,900` updates), val every `2` epochs, early stopping (`patience=5` checks, `min_delta=0.002`), primary selection on patient-averaged `primary_macro_4.dice_all` | **Identical (reuses `run_swin_unetr_fold0_baseline_v2` & crash-consistent recovery)** |
| **Inference & Exclusions** | Ordinary single-view sliding window (`128³`, `overlap=0.5`, Gaussian blend); **no TTA, no freezing, no postprocessing, no new losses, no LR changes** | **Identical** |
| **Output Directory** | `outputs/swin_unetr_fold0_baseline/` (preserved immutable) | `outputs/swin_unetr_fold0_ct_ssl_enc_init/` (strictly isolated) |

### Explicit Transfer & Guard Contract
- Verifies exact file size (`411,162,269` bytes) and SHA-256 (`1cf19eca3ed0472daf33dedd2f095b118db16edac0fc53d9e878f328ca68c988`) before loading with `torch.load(..., map_location="cpu", weights_only=True)`.
- Maps legacy `module.` → `swinViT.` and `.mlp.fc{1,2}.` → `.mlp.linear{1,2}.`; explicitly excludes the **8 documented source-only tensors** (`module.norm.{weight,bias}`, `module.convTrans3d.{weight,bias}`, `module.rotation_head.{weight,bias}`, `module.contrastive_head.{weight,bias}`).
- Rejects any unexpected key, missing encoder tensor, unreviewed shape mismatch, or non-finite tensor; loads assembled complete target state via `strict=True`; **never** calls MONAI's `SwinUNETR.load_from()` (which silently broadcasts `copy_` without `/ 4.0`).

---

## 2. Source, License Evidence & Unresolved Cohort-Overlap Limits

Recorded from the pre-experiment audit ([SWIN_UNETR_PRETRAINED_ENCODER_AUDIT.md](../audit/SWIN_UNETR_PRETRAINED_ENCODER_AUDIT.md), commit `fcb9436fd0899fba5c08dc4687536334ba689ba1`):

| Item | Recorded Evidence & Qualification |
|---|---|
| **Official Artifact** | `model_swinvit.pt` — `Project-MONAI/MONAI-extra-test-data`, release [`0.8.1`](https://github.com/Project-MONAI/MONAI-extra-test-data/releases/tag/0.8.1), asset ID `66378902`, `411,162,269` bytes, local SHA-256 `1cf19eca3ed0472daf33dedd2f095b118db16edac0fc53d9e878f328ca68c988` (GitHub release API supplies no independent checksum or signature; SHA-256 pins inspected bytes). |
| **Reference Commits** | `Project-MONAI/research-contributions@727fe99f78bd0cf23ba950d5bb1274c873c4d8d3`; `Project-MONAI/MONAI-extra-test-data@8a83aaed6632a4cfc11d47c84f7e973099ae0f20`. |
| **License Evidence & Boundary** | Both repositories carry **Apache-2.0** licenses. No asset-specific model card, separate weight-license statement, or substantive release notice was supplied. Retain applicable notices and cite Tang et al., CVPR 2022. No unrestricted redistribution, clinical, or commercial suitability is claimed. |
| **Pretraining Modality & Cohort** | ~`5,050` CT volumes across 5 collections (HNSCC, LUNA16, TCIA CT Colonography, TCIA COVID-19, LIDC; `5,019` official manifest list entries: `4,759` train / `260` val). This is **CT-to-MRI transfer**, not glioma-MRI pretraining. |
| **Unresolved Overlap Limits** | No BraTS MRI use is reported and `0` local BraTS case-ID strings occur in the `5,019` CT manifest entries. However, CT paths and BraTS MRI base IDs lack a common patient-identity mapping, and exact checkpoint training membership was not independently attested. **Do NOT describe this initializer as certified leakage-free, patient-overlap verified, or fully pretrained.** |
| **BraTS Dataset Boundary** | `200/200` case IDs match official BraTS-GLI 2024 training metadata (`syn64735496`), while voxel-level equivalence to the corrected official `v2` release (`2024-06-17`) remains unverified. |

---

## 3. Predeclared Evaluation & Comparison Criteria (Fold 0 Inner Val Only)

Compare both `best.pt` (selected on patient-averaged `primary_macro_4.dice_all`) and `last.pt` under ordinary single-view native-space inference against the frozen scratch SwinUNETR reference (`0.6581058633` best / `0.649192` final) across all `8` inner-validation patient groups (`41` scans):
1. **Primary metric:** Patient-averaged Macro-4 All-State Dice (`ET`, `TC`, `WT`, `RC`).
2. **Secondary aggregate metrics:** Macro-4 Present-Reference Dice; Defined-Only HD95 **with contributing scan/patient counts & excluded FN/FP counts** reported separately from Penalized HD95 (`337 mm`).
3. **Regional diagnostics:** Per-region All-State & Present-Reference Dice (`ET`, `TC`, `WT`, `RC`, `NETC`, `SNFH`), `ET`/`NETC` spatial-overlap vs. disjoint vs. empty-prediction miss counts, empty-reference FP voxel burden **separately** from scan-level empty-reference specificity, and all-4-zero-MRI foreground voxel counts.
4. **Patient-level & efficiency metrics:** Per-patient deltas across all `8` groups, epochs/updates to best and early-stopping trigger, wall time, and peak GPU VRAM.
5. **Scientific scope:** Exploratory single-seed Fold 0 inner-validation comparison on an already-used development holdout; outer test (`8` groups / `41` scans) remains strictly locked.

---

## 4. Opt-In Two-Scan GPU Preflight & Runtime/Storage Estimate

- **Opt-in 2-scan preflight (`RUN_PREFLIGHT = True`, `RUN_TRAINING = False`):** Verifies `model_swinvit.pt` bytes/SHA-256, `126` encoder tensors + `33` non-encoder bit-identity vs. fresh seed-`20260501` scratch model, `50`-epoch sampling-plan parity, actual `SoftmaxDiceCELossV2` forward/backward/`AdamW` step timing & peak VRAM on `(1, 4, 128, 128, 128)`, and a real `2`-scan inner-validation sliding-window probe.
- **Non-guaranteed T4 runtime & storage estimate** (anchored to the completed scratch SwinUNETR T4 baseline, since architecture, batch size, patch size, and schedule are identical):
  - **One-time downloads & cache:** `model_swinvit.pt` (`411.16 MB` / `~0.38 GiB`) + 159-scan disk preprocessing cache (`~13.2 GiB`, `~12 min` cold build).
  - **Training + validation wall time:** Expect `~7–9 hours` if early stopping triggers around epochs `35–42` (or `~9–11 hours` if reaching the full `50`-epoch ceiling; `~11 min` per 41-scan val check). Not guaranteed; depends on T4 throttling and when early stopping triggers.
  - **Checkpoint & output disk footprint:** `~712 MB` per checkpoint (`best.pt` + `last.pt` ≈ `~1.4 GiB`) + `411 MB` source weights + `~13.2 GiB` preprocessing cache ≈ **`~15.0 GiB`** total working storage (fits inside Kaggle's `20 GiB` working disk).
  - **Crash / session-cap recovery:** Identical to the scratch baseline — per-epoch `last.pt`, `best.pt`-before-`last.pt`, startup & per-epoch `run_metadata.json`, and fresh-session staging via `stage_swin_unetr_resumed_run_dir_v2` (with strict cross-initialization rejection).
