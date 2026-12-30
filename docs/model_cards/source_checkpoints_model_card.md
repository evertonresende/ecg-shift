# Model Card: `ecg-shift` CC BY 4.0 Source Checkpoints (`PTB-XL`)

> **Non-Clinical Notice:** These models are research and engineering benchmark
> artifacts only. They are **not** medical devices and must **not** be used for
> clinical diagnosis, triage, screening, or patient care.

## 1. Model Details, Distribution Status, and Cryptographic Inventory (`S = 3` Seeds)

All checkpoints below were trained strictly on `PTB-XL 1.0.3` folds 1 to 8 (`n = 17,417`,
early-stopped on fold 9 `n = 2,183`) and verified locally by SHA-256
([phase2_checkpoints.md](../../reports/tables/phase2_checkpoints.md),
[phase5b_multiseed_checkpoints.md](../../reports/tables/phase5b_multiseed_checkpoints.md)).
**Distribution status:** checkpoint files are archived locally with verified SHA-256
digests and are **pending public upload** (Hugging Face / Zenodo DOI download URLs
will be added upon public release; full reproduction commands are in
[data_availability_and_reproducibility.md](../data_availability_and_reproducibility.md)):

| Artifact | Architecture (SSL Exposure) | Seed | Best Val AUROC | Params | SHA-256 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `ecg_jepa_ft_ptbxl.safetensors` | `ECG-JEPA` FT (SSL-seen China, unseen `G12EC`) | 42 | 0.9872 | 85,379,334 | `c16201d68e4a14da399c2892a08a1cef03181eac04e415a5db2e31f01bed8026` |
| `ecg_jepa_ft_ptbxl_seed137.safetensors` | `ECG-JEPA` FT (SSL-seen China, unseen `G12EC`) | 137 | 0.9879 | 85,379,334 | `11812cfebcc9aa815e105f872aa756357e8451cfdb6c6e97c33a3bb5564d57be` |
| `ecg_jepa_ft_ptbxl_seed2026.safetensors` | `ECG-JEPA` FT (SSL-seen China, unseen `G12EC`) | 2026 | 0.9876 | 85,379,334 | `cb4658d3caa8b178ea515c5dc2555a7b5b5611b7404800293e03c614f56e1a80` |
| `ecg_jepa_lp_head_ptbxl.safetensors` | Frozen `ECG-JEPA` SSL + Linear Head | 42 | 0.9876 | 4,614 | `9f906e5d24ab...` (see `phase2_checkpoints.csv`) |
| `xresnet1d101_ptbxl.safetensors` | Clean-room `XResNet1D101` (100% SSL-unseen) | 42 | 0.9874 | 33,045,766 | `c2db5aef479735395e66c114868b8029516e3175d641ec6834ce8c9684bf3bc0` |
| `xresnet1d101_ptbxl_seed137.safetensors` | Clean-room `XResNet1D101` (100% SSL-unseen) | 137 | 0.9875 | 33,045,766 | `120a8c04402fe02b1853ec4510e1b64e28b9321a20a046f708281734e3750fd4` |
| `xresnet1d101_ptbxl_seed2026.safetensors` | Clean-room `XResNet1D101` (100% SSL-unseen) | 2026 | 0.9870 | 33,045,766 | `c7ee42a35d147079369e032d80327a49ea8744681e13e1a1ef465a1fc43c0922` |
| `inceptiontime1d_ptbxl_seed42.safetensors` | Clean-room `InceptionTime1D` (100% SSL-unseen) | 42 | 0.9834 | 918,534 | `d3825e59b0156856a1a5cbc3e2f8da8fe50f21d6a6f4541c9da20c6c37a72d2c` |
| `inceptiontime1d_ptbxl_seed137.safetensors` | Clean-room `InceptionTime1D` (100% SSL-unseen) | 137 | 0.9823 | 918,534 | `e4112da4ea3ca13ddde855f8e36c58d86eb307517e1697bcf6e5a6559ba89d3b` |
| `inceptiontime1d_ptbxl_seed2026.safetensors` | Clean-room `InceptionTime1D` (100% SSL-unseen) | 2026 | 0.9832 | 918,534 | `ba5df2d803c191669de77247973eb06856bae45269d1ebe371b433c95803650e` |

- **Canonical 8 independent leads (exact order required via `sig_name`, never numeric index):**
  `["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]`.
- **Scaling:** Physical millivolts (`mV`), **no per-record z-scoring**.
- **Resampling:** `scipy.signal.resample_poly(..., padtype="line")` to `250 Hz` (`2,500` samples = `10 s`).
- **Targets (6 primary binary multi-label outputs):** `AF`, `SB`, `STach`, `1AVB`, `LBBB`, `RBBB`.
  Incomplete bundle branch blocks (`IRBBB`, `ILBBB`) are excluded from complete `RBBB`/`LBBB`.
- **Licenses:** MIT (code), CC BY 4.0 (weights). Upstream `ECG-JEPA` backbone from
  `sehunfromdaegu/ECG_JEPA` (commit `d937ad2c`, MIT License), paper `arXiv:2410.08559v5`
  (CC BY 4.0), checkpoint `multiblock_epoch100.pth`
  (SHA-256 `61334869f905a7d6de32bc573c60024eaf6efba7c35c0e45fc2ea7d52b6ff66e`).
- **ODbL Isolation Guarantee:** `MIMIC-IV-ECG` (ODbL v1.0) was **never** used to train, tune,
  or calibrate any weight in these checkpoints. No GPL-3.0 code was copied.

## 2. Intended Use and Out-of-Scope Uses

- **Intended use:** Reproducible benchmarking of cross-hospital ECG distribution shift,
  calibration degradation under hospital label-policy shifts, and label-budgeted domain
  adaptation (`L0` to `L5`).
- **Out-of-scope uses:** Clinical decision-making, automated triage, pediatric ECG
  interpretation (training cohort `PTB-XL` is >99.3% adult), or uncalibrated zero-shot
  deployment on external hospitals without target-site recalibration (`L2 BCTS` minimum).

## 3. Evaluation Summary

- **Internal test (`PTB-XL` fold 10, `n = 2,198`, 3-seed mean +/- SD):**
  - `ECG-JEPA (FT)`: Macro-AUROC `0.9858 +/- 0.0002`, AUPRC `0.8101`, Brier `0.0118`, ECE `0.0088`
  - `XResNet1D101`: Macro-AUROC `0.9833 +/- 0.0005`, AUPRC `0.8047`, Brier `0.0133`, ECE `0.0116`
  - `InceptionTime1D`: Macro-AUROC `0.9811 +/- 0.0013`, AUPRC `0.7742`, Brier `0.0144`, ECE `0.0114`
  - `ECG-JEPA (SSL+LP, seed=42)`: Macro-AUROC `0.9860`, AUPRC `0.8140`, ECE `0.0074`, `|CITL| = 0.2004`
- **Locked external SSL-unseen test (`G12EC`, `n = 10,277` QA-valid, single-pass, `seed = 42`):**
  - Zero-shot `ECG-JEPA (FT)` `L0`: Macro-AUROC `0.9674`, `|CITL| = 1.8660` (severe `SB` miscalibration from 50 to 60 bpm label-policy shift).
  - After `L2 BCTS` (`N = 256`, 7 params): `|CITL|` drops `4.2x` (`1.8660 -> 0.4391`).
  - After `L3 Linear` (`N = pool`, 4,614 params): Macro-AUROC `0.9766`, `|CITL| = 0.0741`.
  - After `L4 Arm S` (`N = pool`, 446,982 params, 0.52% of encoder): Macro-AUROC `0.9773`, Macro-AUPRC `0.8745`, `|CITL| = 0.1087`.

## 4. Known Limitations and Risks

1. **Zero-shot probability miscalibration under label-policy shift:** Source checkpoints
   trained on `PTB-XL` reflect `PTB-XL`'s ~50 bpm effective threshold for `SB`. Deploying
   uncalibrated `L0` probabilities at `p >= 0.5` on hospitals enforcing `< 60 bpm` misses
   **97.0% (`G12EC`) to 98.1% (`Chapman-Shaoxing`)** of `SB` cases inside the 50 to 60
   bpm zone (accounting for **93.6% to 96.0%** of all zero-shot `SB` false negatives).
2. **SSL exposure asymmetry:** `ECG-JEPA`'s upstream SSL backbone saw `ecg-arrhythmia 1.0.0`
   (`Chapman-Shaoxing` and `Ningbo`) during self-supervised pretraining. `G12EC` is strictly
   SSL-unseen and label-unseen; `XResNet1D101` and `InceptionTime1D` are 100% SSL-unseen
   across all target cohorts.
3. **Demographic and hardware shifts:** Site fingerprints remain linearly recoverable from
   frozen embeddings (`62.9%` to `68.3%` 4-hospital accuracy). Always audit demographic
   subgroups (sex, age bands) and local calibration before any research deployment.
