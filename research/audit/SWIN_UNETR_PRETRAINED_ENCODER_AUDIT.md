# SwinUNETR pretrained encoder audit

Audit date: 2026-12-09. Scope: official-source review, restricted checkpoint inspection, CPU tensor-transfer verification, and reported pretraining-cohort review. **No training, GPU model execution, MRI inference, or baseline checkpoint modification.** A tiny synthetic convolution checks channel-adaptation arithmetic only.

## Decision

`model_swinvit.pt` is an **officially linked, conditionally compatible CT self-supervised encoder candidate**, not a drop-in four-channel MRI segmentation checkpoint. It is suitable for preparing an explicitly labeled transfer-initialization experiment, subject to the provenance/license qualifications below. No accuracy improvement is established and no experiment has been launched.

The existing SwinUNETR reference remains fresh initialization, displayed best epoch 28 / 3,304 updates, ordinary single-view inference, Fold 0 inner-validation Macro-4 All-State Dice **0.6581058633**. Mirror TTA remains a documented negative result under the primary metric.

## 1. Official artifact and source identity

The [MONAI self-supervised pretraining README](https://github.com/Project-MONAI/research-contributions/blob/727fe99f78bd0cf23ba950d5bb1274c873c4d8d3/SwinUNETR/Pretrain/README.md) links this exact artifact. The [BTCV README](https://github.com/Project-MONAI/research-contributions/blob/727fe99f78bd0cf23ba950d5bb1274c873c4d8d3/SwinUNETR/BTCV/README.md) distinguishes it from supervised organ-segmentation checkpoints.

| Field | Audited value |
| --- | --- |
| Artifact | `model_swinvit.pt` |
| Publisher/host | `Project-MONAI/MONAI-extra-test-data` |
| Release | [`0.8.1`](https://github.com/Project-MONAI/MONAI-extra-test-data/releases/tag/0.8.1) |
| Download | [Official release asset](https://github.com/Project-MONAI/MONAI-extra-test-data/releases/download/0.8.1/model_swinvit.pt) |
| GitHub release asset ID | `66378902` |
| Bytes | `411162269` |
| Asset created / last updated | `2022-05-23T16:38:42Z` / `2022-05-23T16:40:11Z` |
| Locally computed SHA-256 | `1cf19eca3ed0472daf33dedd2f095b118db16edac0fc53d9e878f328ca68c988` |
| Reference source commit | `727fe99f78bd0cf23ba950d5bb1274c873c4d8d3` |
| Artifact repository reference commit | `8a83aaed6632a4cfc11d47c84f7e973099ae0f20` |

The release API supplies no independent digest for this asset. The local SHA-256 pins the bytes actually inspected; it is not a separately published publisher checksum or a signature. The artifact loaded successfully using `torch.load(..., map_location="cpu", weights_only=True)` in `ml_env_fixed` (PyTorch 2.5.1, MONAI 1.5.2). No checkpoint-supplied code was imported. The checkpoint contains `epoch`, `state_dict`, and `optimizer`; its optimizer and epoch are **not** initialization state for a new glioma experiment.

### License evidence and boundary

- The [research-contributions source license](https://github.com/Project-MONAI/research-contributions/blob/727fe99f78bd0cf23ba950d5bb1274c873c4d8d3/LICENSE) is Apache-2.0.
- The [artifact-host repository license](https://github.com/Project-MONAI/MONAI-extra-test-data/blob/8a83aaed6632a4cfc11d47c84f7e973099ae0f20/LICENSE) is also Apache-2.0.
- No asset-specific model card, separate weight-license statement, or substantive release-body notice was supplied by the inspected release. These observations record repository-level evidence; they do not establish an independently verified weight-specific licensing grant or the terms of every source dataset. Retain applicable notices and cite the pretraining paper. No unrestricted redistribution, clinical, or commercial suitability is claimed by this audit.

## 2. Pretraining data and overlap assessment

The official README and [Tang et al., CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Tang_Self-Supervised_Pre-Training_of_Swin_Transformers_for_3D_Medical_Image_Analysis_CVPR_2022_paper.html) describe approximately **5,050 CT volumes**, with self-supervised rotation, reconstruction, and contrastive objectives. This is **CT-to-MRI transfer**, not a glioma-MRI pretrained model. The five named collections are HNSCC, LUNA16, TCIA CT Colonography, TCIA COVID-19, and LIDC.

The official release file lists were retrieved without downloading any scans:

| Official file list | Training entries | Validation entries |
| --- | ---: | ---: |
| `dataset_HNSCC_0.json` | 1,222 | 65 |
| `dataset_LUNA16_0.json` | 843 | 45 |
| `dataset_TCIAcolon_v2_0.json` | 1,522 | 77 |
| `dataset_TCIAcovid19_0.json` | 722 | 49 |
| `dataset_LIDC_0.json` | 450 | 24 |
| Total list entries | 4,759 | 260 |

These lists contain **5,019 entries**, not an exact reconstruction of the approximate 5,050-volume cohort. Entries are not asserted to be unique patients. Exact image-path strings do not intersect between the training and validation lists within each collection. No local BraTS case-ID strings occur in these lists.

**Overlap verdict:** no BraTS MRI use is reported by this candidate's documented pretraining sources, and no exact BraTS case-ID string match was found. This is not proof of complete patient disjointness: CT paths and BraTS MRI base IDs do not provide a common patient-identity mapping. The exact training membership of these checkpoint bytes was not independently reconstructed or attested. Do not describe the initializer as "certified leakage-free" or "patient-overlap verified." Supervised BraTS checkpoints are not interchangeable with this candidate and would need a separate overlap audit.

## 3. Exact compatibility with our MONAI 1.5.2 baseline

The [official SSL architecture source](https://github.com/Project-MONAI/research-contributions/blob/727fe99f78bd0cf23ba950d5bb1274c873c4d8d3/SwinUNETR/Pretrain/models/ssl_head.py) specifies feature size 48, four two-block stages, attention heads `(3, 6, 12, 24)`, patch size 2, and window size 7. These match the structural settings of our standard `use_v2=False` encoder. The actual checkpoint is a legacy key layout; shape inspection, not the current source alone, determines transfer coverage.

| Actual tensor check | Result |
| --- | --- |
| Source state tensors | 134; all floating tensors finite |
| Exactly shape-matched encoder state tensors | 125 |
| Shape-mismatched tensor | Patch embedding kernel only |
| Source input kernel | `[48, 1, 2, 2, 2]` |
| Our input kernel | `[48, 4, 2, 2, 2]` |
| Encoder state tensors after explicit adaptation | 126, including non-parameter buffers |
| Full model parameters | **62,192,039** |
| Transferred encoder parameters including adapted kernel | **8,063,154 (12.965%)** |
| Parameters remaining freshly initialized | **54,128,885** |
| Non-encoder state tensors | 33, bit-identical before and after audit transfer |

**62.19M is the full SwinUNETR parameter count, not the transformer encoder count.** The convolutional branches, bottleneck, decoder, and five-class output layer remain freshly initialized from seed `20260501`. Shape coverage does not establish useful learned features or improved MRI segmentation.

### Mapping and explicit exclusions

- Map the legacy `module.` prefix to `swinViT.`.
- Rename `.mlp.fc1.` / `.mlp.fc2.` to MONAI 1.5.2 `.mlp.linear1.` / `.mlp.linear2.`.
- Explicitly exclude these eight source tensors: `module.norm.{weight,bias}`, `module.convTrans3d.{weight,bias}`, `module.rotation_head.{weight,bias}`, and `module.contrastive_head.{weight,bias}`. They have no matching target entries; they are not transferred into the segmentation decoder.
- Verify every remaining encoder key and buffer. Reject any unreviewed missing key or shape mismatch. Do not rely on an uninspected `strict=False` call.

## 4. One-to-four-channel adaptation proof

The candidate adaptation audited here is:

```python
weight_4ch = weight_1ch.repeat(1, 4, 1, 1, 1) / 4.0
# Copy the matching patch-embedding bias unchanged.
```

For four identical input channels this preserves the original single-channel projection, within FP32 arithmetic. A synthetic CPU check measured maximum absolute error **4.76837158203125e-07**. For real four-contrast MRI, it initially applies the CT kernel to the channel average; that is an experimental initialization policy, not an established optimum. The four MRI modalities and normalization are not changed.

The temporary transfer assembled the complete target state and loaded with `strict=True`. All 126 encoder state tensors matched their intended source/adapted values exactly. Hashing all 33 non-encoder state tensors before and after confirmed they were unchanged.

**Legacy-loader trap:** MONAI 1.5.2 `SwinUNETR.load_from()` uses `Tensor.copy_` for the patch kernel. A CPU probe confirmed that this operation can silently broadcast the single-channel kernel across four channels **without dividing by four**. Do not assume it will reject the mismatch or implement the audited scaling. An eventual experiment needs an explicit shape-checked loader.

An alternative would retain a random patch-embedding projection and transfer only the remaining encoder tensors. That is a different initialization policy and must not be silently substituted or selected after inspecting validation scores. Neither policy was evaluated for accuracy in this audit.

## 5. Reproduce the compatibility proof without training

Download the official asset into an ignored local directory, then run from the repository root:

```powershell
conda run -n ml_env_fixed python research/audit/audit_swin_unetr_pretrained_encoder.py --checkpoint outputs/swin_unetr_pretrained_audit/model_swinvit.pt --output-json outputs/swin_unetr_pretrained_audit/reproducible_cpu_audit.json
```

The audit utility requires the exact checkpoint SHA-256, uses CPU-only tensor operations and restricted loading, validates explicit key coverage, and never calls the segmentation model's forward method or saves a model. It is an audit, **not a production pretrained trainer or model factory**.

Ignored evidence under `outputs/swin_unetr_pretrained_audit/` includes the original checkpoint, official source/license/release snapshots, `checkpoint_provenance.json`, five CT file lists, `pretraining_manifest_audit.json`, `tensor_compatibility_audit.json`, `explicit_transfer_verification.json`, and `reproducible_cpu_audit.json`. No MRI datasets were downloaded for this audit.

## 6. Boundary for any next experiment

No baseline runner, config, notebook, checkpoints, or previous predictions were changed. No new training recipe is prepared or launched here.

If the candidate is selected, prepare a separate **CT self-supervised encoder initialization plus declared 1-to-4-channel adaptation** experiment against the frozen scratch reference. Preserve the same four-channel/five-class model, seed, Fold 0 split, preprocessing, sampling/augmentation, unweighted loss, AdamW/cosine schedule, 50-epoch ceiling, validation cadence, early stopping, selection metric, and ordinary single-view inference. Initialize a fresh optimizer/scheduler/scaler; do not resume the pretraining checkpoint's epoch or optimizer. Verify the unchanged randomly initialized CNN parameters and sampling-plan parity. Keep both opt-in execution switches false in any new notebook until reviewed.

Any results remain exploratory, single-seed Fold 0 inner-validation findings on an already-used development holdout. The 41 outer-test scans stay locked. Pretraining may help, hurt, or leave performance unchanged; this audit establishes compatibility with qualifications, not an accuracy result or a resolution of small-ET/empty-RC errors.
