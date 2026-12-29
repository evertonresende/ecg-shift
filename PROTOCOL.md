# Pre-Registration Protocol for Locked External Evaluation (`G12EC`)

> **Protocol Status:** `FROZEN`
>
> Frozen at Gate 2 after completing Phases 0, 1, 2, and 3 on `PTB-XL`,
> `Chapman-Shaoxing`, and `Ningbo` with zero model selection, calibration, or
> hyperparameter tuning on `G12EC`. Cryptographic SHA-256 digests of this document and
> `configs/frozen_g12ec.yaml` are committed in `configs/frozen_g12ec_lock.json` and
> verified programmatically by `verify_g12ec_unlock_gate()` before executing
> `scripts/run_phase4_g12ec.py` strictly once without re-tuning.
>
> **Research Disclaimer:** `ecg-shift` is a research and engineering benchmark only. It
> is not a medical device and is not intended for clinical use.

## 1. Scientific Objective and Primary Hypotheses

`ecg-shift` separates hospital label-policy shift from physiological/hardware signal
shift in 12-lead electrocardiography and evaluates label-budgeted domain adaptation
under strict, auditable target label accounting.

Primary pre-registered hypotheses tested once on locked `G12EC` (`n = 10,344`):

1. **H1 (Label-free calibration vs. zero-shot):** Inductive label-free `L1` adaptation
   (`Saerens EM` prior adjustment and `AdaBN` for `XResNet1D101`, fit strictly on the
   disjoint unlabeled pool) is tested against `L0` on macro absolute
   calibration-in-the-large intercept (`|CITL|`) without reading any target label
   (`N = 0`).
2. **H2 (Few-shot BCTS vs. zero-shot):** `L2` Bias-Corrected Temperature Scaling
   ($C + 1 = 7$ parameters: 1 shared temperature + 6 class biases, `l2_reg = 1e-4`)
   reduces calibration error (`|CITL|`, ECE, Brier) at `N = 256` target labels without
   altering within-class discrimination.
3. **H3 (Two-arm LoRA Arm S vs. Arm B):** Source-initialized LoRA (`L4 Arm S`,
   starting from `PTB-XL`-finetuned `ECG-JEPA` and merged in `fp32` via
   `merge_and_unload(safe_merge=True)` with tolerance `<= 1e-4`) improves macro-AUROC
   over backbone-direct LoRA (`L4 Arm B`) in the few-shot regime (`N = 256`,
   `N = 1024`).
4. **H4 (Parameter-efficient LoRA vs. Full FT):** At `N = pool`, `L4 Arm S` (`446,982`
   trainable parameters, `0.52%` of the 85.4M encoder) is non-inferior to `L5` full
   fine-tuning within a pre-specified practical margin of **`0.010` macro-AUROC**
   (lower 95% bootstrap CI bound of `AUROC(L4 Arm S) - AUROC(L5) > -0.010`).

## 2. Locked Cohort Definitions and Signal QA Policy

- **Source cohort (`PTB-XL 1.0.3`, CC BY 4.0):** folds 1 to 8 train (`17,417` QA-valid
  records; exact frozen training priors recorded in `configs/frozen_g12ec.yaml`), fold
  9 validation (`2,183`), fold 10 internal test (`2,198`). Rhythm SCP codes are parsed
  by key presence (never filtered by `likelihood > 0`).
- **Development target (`Chapman-Shaoxing`, `JS00001..JS10646`, CC BY 4.0):** `10,246`
  valid WFDB headers (`10,231` QA-valid 8-lead 250 Hz records). Used for all Phase 3
  schedule verification.
- **Label-policy diagnostic cohort (`Ningbo`, `JS10647..JS45551`, CC BY 4.0):**
  `34,904` valid WFDB headers (`33,328` QA-valid records; `1,576` excluded due to flat
  or non-finite precordial leads). Raw `AF` is masked (`mask_AF = 0`), evaluated on 5
  valid classes plus composite `af_or_afl` sensitivity.
- **Locked external test (`G12EC`, `challenge-2021 1.0.3`, CC BY 4.0):** `10,344`
  records verified via directory indexes `g1/` through `g11/` (`0/231` `LBBB + RBBB`
  co-labels). Never used for model selection, early stopping, or hyperparameter tuning.
- **Non-training diagnostic cohort (`MIMIC-IV-ECG 1.0`, ODbL v1.0):** fixed
  5,000-subject subset (`seed = 42`), strictly excluded from model training and
  published weights; used only for Track B FLAC `516`, Welch PSD, frozen embedding site
  probe, and `wfdb.processing.xqrs` heart rate validation.
- **Canonical waveform standard:** 8 independent leads (`I, II, V1, V2, V3, V4, V5,
  V6`) selected strictly by normalized `sig_name`, asserted in physical `mV` (no
  per-record z-scoring), resampled to `250 Hz` via `scipy.signal.resample_poly(...,
  padtype="line")`, and screened by `check_signal_quality`.

## 3. Frozen Checkpoints and Adaptation Schedules

- **Immutable Phase 2 source checkpoints (SHA-256 verified before loading):**
  - `xresnet1d101_ptbxl.safetensors`:
    `c2db5aef479735395e66c114868b8029516e3175d641ec6834ce8c9684bf3bc0`
  - `ecg_jepa_ft_ptbxl.safetensors`:
    `c16201d68e4a14da399c2892a08a1cef03181eac04e415a5db2e31f01bed8026`
  - `multiblock_epoch100.pth` (`ECG-JEPA` SSL):
    `61334869f905a7d6de32bc573c60024eaf6efba7c35c0e45fc2ea7d52b6ff66e`
- **Frozen schedules (verbatim from Phase 3, stored in `configs/frozen_g12ec.yaml`):**
  - `L1`: inductive `Saerens EM` + `AdaBN` (`batch_size = 128`) fit strictly on the
    disjoint unlabeled candidate pool.
  - `L2` BCTS: `l2_reg = 1e-4` ($C + 1 = 7$ parameters).
  - `L3` Linear head (cached frozen features): `epochs = 25` (`N = 256`, `1024`) / `15`
    (`pool`), `lr = 3e-3`, `weight_decay = 1e-4`.
  - `L4` Two-arm LoRA (`Arm S` vs. `Arm B`): `r = 8`, `alpha = 16`, `dropout = 0.05`,
    `target_modules = ["qkv", "proj"]`, `lr = 3e-4`, `weight_decay = 1e-2`, `epochs =
    15 / 12 / 8` for `N = 256 / 1024 / pool`, mandatory `fp32` merge check `<= 1e-4`.
  - `L5` Full fine-tuning (`pool` only): `XResNet1D101` `15` epochs (`lr = 3e-4`,
    `weight_decay = 1e-2`); `ECG-JEPA` `8` epochs (`lr = 3e-4`, `encoder_lr = 3e-5`,
    `weight_decay = 1e-2`).

## 4. Target Endpoints, Sensitivity Slices, and Statistical Inference

- **Primary classes (`C = 6`):** `AF`, `SB`, `STach`, `1AVB`, `LBBB`, `RBBB`
  (`IRBBB`/`ILBBB` excluded from complete `RBBB`/`LBBB`).
- **Primary endpoints:** Macro-AUROC and Van Calster calibration (`CITL` and slope).
- **Secondary endpoints:** Macro-AUPRC, Brier score, uniform 15-bin ECE, equal-mass
  15-bin ACE.
- **Pre-specified sensitivity analyses:**
  1. **Adult-only slice (`age >= 18`)** across all evaluated `(method, budget)` pairs.
  2. **G12EC rhythm-annotated slice (`has_rhythm_label == 1`, `n = 5,801` / `56.1%`)**
     reported alongside the primary full-cohort (`n = 10,344`) evaluation to account
     for G12EC's 43.9% morphological-only recordings.
  3. **`SB` physiological HR-zone error decomposition** via `wfdb.processing.xqrs`
     (`< 50 bpm`, `50 to 60 bpm` policy-disagreement zone, `>= 60 bpm`).
- **Strict label accounting and paired draws:** `N in {256, 1024, pool}` (`50%`
  adaptation pool / `50%` disjoint evaluation holdout at natural site prevalence,
  `K = 5 / 5 / 3`, `seed = 42`), enforced programmatically by `LabelBudgetLedger`.
- **Statistical inference:** cohort-consistent replicate-averaged paired bootstrap
  (`B = 1000`, `seed = 42`) with step-down Holm-Bonferroni FWER across superiority
  tests and one-sided 95% CI lower bound test (`> -0.010`) for `H4` non-inferiority.
- **Single-pass commitment:** execute `scripts/run_phase4_g12ec.py` strictly once and
  publish the exact outputs and cryptographic audit receipt regardless of outcome.
