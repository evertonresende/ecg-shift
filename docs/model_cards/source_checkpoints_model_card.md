# Model Card: `ecg-shift` CC BY 4.0 Source Checkpoints (`PTB-XL`)

> **Non-Clinical Notice:** These models are research and engineering benchmark
> artifacts only. They are **not** medical devices and must **not** be used for
> clinical diagnosis, triage, screening, or patient care.

## 1. Model Details

| Artifact | Architecture | License | Pretraining Data | Supervised Training Data | Input Spec | SHA-256 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `xresnet1d101_ptbxl.safetensors` | Clean-room `XResNet1D101` (33.0M params) | MIT (code), CC BY 4.0 (weights) | None (random init) | `PTB-XL 1.0.3` folds 1 to 8 (`n = 17,417`) | `(B, 8, 2500)`, physical `mV`, `250 Hz` | `c2db5aef479735395e66c114868b8029516e3175d641ec6834ce8c9684bf3bc0` |
| `ecg_jepa_lp_head_ptbxl.safetensors` | Frozen `ECG-JEPA` ViT + Linear Head (4,614 trainable params) | MIT (code), CC BY 4.0 (weights) | `ecg-arrhythmia 1.0.0` + `CODE-15%` (CC BY 4.0) | `PTB-XL 1.0.3` folds 1 to 8 (`n = 17,417`) | `(B, 8, 2500)`, physical `mV`, `250 Hz` | `9f906e5d24ab...` (see `reports/tables/phase2_checkpoints.csv`) |
| `ecg_jepa_ft_ptbxl.safetensors` | Full fine-tuned `ECG-JEPA` (85.4M params, Arm S base) | MIT (code), CC BY 4.0 (weights) | `ecg-arrhythmia 1.0.0` + `CODE-15%` (CC BY 4.0) | `PTB-XL 1.0.3` folds 1 to 8 (`n = 17,417`) | `(B, 8, 2500)`, physical `mV`, `250 Hz` | `c16201d68e4a14da399c2892a08a1cef03181eac04e415a5db2e31f01bed8026` |

- **Canonical 8 independent leads (exact order required via `sig_name`, never numeric index):**
  `["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]`.
- **Scaling:** Physical millivolts (`mV`), **no per-record z-scoring**.
- **Resampling:** `scipy.signal.resample_poly(..., padtype="line")` to `250 Hz` (`2,500` samples = `10 s`).
- **Targets (6 primary binary multi-label outputs):** `AF`, `SB`, `STach`, `1AVB`, `LBBB`, `RBBB`.
  Incomplete bundle branch blocks (`IRBBB`, `ILBBB`) are excluded from complete `RBBB`/`LBBB`.
- **Upstream Backbone Attribution:** `sehunfromdaegu/ECG_JEPA` (commit `d937ad2c`, MIT License),
  paper `arXiv:2410.08559v5` (CC BY 4.0), checkpoint `multiblock_epoch100.pth`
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

- **Internal test (`PTB-XL` fold 10, `n = 2,198`):**
  - `XResNet1D101`: Macro-AUROC `0.9829`, Macro-AUPRC `0.8011`, `ECE = 0.0110`, `|CITL| = 0.7878`
  - `ECG-JEPA (SSL+LP)`: Macro-AUROC `0.9860`, Macro-AUPRC `0.8140`, `ECE = 0.0074`, `|CITL| = 0.2004`
  - `ECG-JEPA (FT)`: Macro-AUROC `0.9861`, Macro-AUPRC `0.8125`, `ECE = 0.0090`, `|CITL| = 0.9514`
- **Locked external SSL-unseen test (`G12EC`, `n = 10,277` QA-valid, single-pass):**
  - Zero-shot `ECG-JEPA (FT)` `L0`: Macro-AUROC `0.9674`, `|CITL| = 1.8660` (severe `SB` miscalibration from 50 to 60 bpm label-policy shift).
  - After `L2 BCTS` (`N = 256`, 7 params): `|CITL|` drops `4.2x` (`1.8660 -> 0.4391`).
  - After `L3 Linear` (`N = 1,024`, 4,614 params): Macro-AUROC `0.9715`, `|CITL| = 0.2101`.
  - After `L4 Arm S` (`N = pool`, 446,982 params, 0.52% of encoder): Macro-AUROC `0.9773`, Macro-AUPRC `0.8745`, `|CITL| = 0.1087`.

## 4. Known Limitations and Risks

1. **Zero-shot probability miscalibration under label-policy shift:** Source checkpoints
   trained on `PTB-XL` reflect `PTB-XL`'s ~50 bpm effective threshold for `SB`. Deploying
   uncalibrated `L0` probabilities at `p >= 0.5` on hospitals enforcing `< 60 bpm` misses
   93.6% to 96.0% of `SB` cases in the 50 to 60 bpm zone.
2. **SSL exposure asymmetry:** `ECG-JEPA`'s upstream SSL backbone saw `ecg-arrhythmia 1.0.0`
   (`Chapman-Shaoxing` and `Ningbo`) during self-supervised pretraining. `G12EC` is strictly
   SSL-unseen and label-unseen; `XResNet1D101` and `InceptionTime1D` are 100% SSL-unseen
   across all target cohorts.
3. **Demographic and hardware shifts:** Site fingerprints remain linearly recoverable from
   frozen embeddings (`62.9%` to `68.3%` 4-hospital accuracy). Always audit demographic
   subgroups (sex, age bands) and local calibration before any research deployment.
