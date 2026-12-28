# Pre-Registration Protocol for Locked External Evaluation (`G12EC`)

> **Protocol Status:** `DRAFT` (Pre-Gate 2)
>
> This document MUST remain in `DRAFT` status while Phases 2 and 3 run on `PTB-XL`,
> `Chapman-Shaoxing`, and `Ningbo`. Before running a single forward pass of any model
> on `G12EC`, all TBD hyperparameters from Phase 3 must be filled in, the status in
> `configs/frozen_g12ec.yaml` must be switched to `FROZEN`, SHA-256 checksums of both
> files must be recorded in git, and `G12EC` must be evaluated strictly once without
> re-tuning.
>
> **Research Disclaimer:** `ecg-shift` is a research and engineering benchmark only. It
> is not a medical device and is not intended for clinical use.

## 1. Scientific Objective and Primary Hypotheses

`ecg-shift` separates hospital label-policy shift from physiological/hardware signal
shift in 12-lead electrocardiography and evaluates label-budgeted domain adaptation
under strict, auditable target label accounting.

Primary pre-registered hypotheses to be tested once on locked `G12EC` (`n = 10,344`):

1. **H1 (Label-free calibration vs. zero-shot):** Label-free `L1` adaptation
   (`Saerens EM` prior adjustment and `AdaBN` for `XResNet1D101`) reduces macro
   absolute calibration-in-the-large intercept (`|CITL|`) relative to `L0` without
   reading any target label (`N = 0`).
2. **H2 (Few-shot BCTS vs. zero-shot):** `L2` Bias-Corrected Temperature Scaling
   ($C + 1 = 7$ parameters: 1 shared temperature + 6 class biases) reduces calibration
   error (`|CITL|`, ECE, Brier) at `N = 256` target labels without altering within-class
   discrimination.
3. **H3 (Two-arm LoRA Arm S vs. Arm B):** Source-initialized LoRA (`L4 Arm S`,
   starting from `PTB-XL`-finetuned `ECG-JEPA` and merged in `fp32` via
   `merge_and_unload(safe_merge=True)`) improves macro-AUROC over backbone-direct LoRA
   (`L4 Arm B`) in the few-shot regime (`N = 256`, `N = 1024`).
4. **H4 (Parameter-efficient LoRA vs. Full FT):** At `N = pool`, `L4 Arm S` is
   non-inferior to `L5` full fine-tuning within a pre-specified practical margin of
   **`0.010` macro-AUROC** (lower 95% bootstrap CI bound of `AUROC(L4 Arm S) -
   AUROC(L5) > -0.010`) while updating only a small fraction of encoder parameters.

## 2. Locked Cohort Definitions and Signal QA Policy

- **Source cohort (`PTB-XL 1.0.3`, CC BY 4.0):** folds 1 to 8 train (`17,418`), fold 9
  validation (`2,183`), fold 10 internal test (`2,198`). Rhythm SCP codes are parsed by
  key presence (never filtered by `likelihood > 0`).
- **Development target (`Chapman-Shaoxing`, `JS00001..JS10646`, CC BY 4.0):** `10,246`
  valid WFDB headers (`10,231` QA-valid 8-lead 250 Hz records). Used for all Phase 3
  hyperparameter selection, schedule choices, and calibration method tuning.
- **Label-policy diagnostic cohort (`Ningbo`, `JS10647..JS45551`, CC BY 4.0):**
  `34,904` valid WFDB headers (`33,328` QA-valid records; `1,576` excluded due to flat
  or non-finite precordial leads, predominantly pediatric limb-lead-only ECGs). Raw `AF`
  is masked (`None`, `mask_AF = 0`), evaluated on 5 valid classes plus composite
  `af_or_afl` sensitivity.
- **Locked external test (`G12EC`, `challenge-2021 1.0.3`, CC BY 4.0):** `10,344`
  records verified via directory indexes `g1/` through `g11/`. Never used for model
  selection, early stopping, or hyperparameter tuning.
- **Non-training diagnostic cohort (`MIMIC-IV-ECG 1.0`, ODbL v1.0):** fixed
  5,000-subject subset (`seed = 42`), strictly excluded from model training and
  published weights; used only for Track B FLAC `516`, Welch PSD, frozen embedding site
  probe, and `wfdb.processing.xqrs` heart rate validation.
- **Canonical waveform standard:** 8 independent leads (`I, II, V1, V2, V3, V4, V5,
  V6`) selected strictly by normalized `sig_name`, asserted in physical `mV` (no
  per-record z-scoring), resampled to `250 Hz` via `scipy.signal.resample_poly(...,
  padtype="line")`, and screened by `check_signal_quality`.

## 3. Target Endpoints and Sensitivity Slices

- **Primary classes (`C = 6`):** `AF`, `SB`, `STach`, `1AVB`, `LBBB`, `RBBB`
  (`IRBBB`/`ILBBB` excluded from complete `RBBB`/`LBBB`).
- **Primary endpoints:**
  1. Macro-AUROC across the 6 primary classes.
  2. Van Calster calibration-in-the-large intercept (`CITL`, slope fixed at 1) and
     calibration slope.
- **Secondary endpoints:** Macro-AUPRC, Brier score, uniform 15-bin ECE, equal-mass
  15-bin ACE.
- **Pre-specified sensitivity analyses:**
  1. **Adult-only slice (`age >= 18`):** confirms robustness to the minor pediatric
     tail across sites.
  2. **G12EC rhythm-annotated slice (`has_rhythm_label == 1`, `n = 5,801` / `56.1%`):**
     reported alongside the primary full-cohort (`n = 10,344`) G12EC evaluation to
     account for G12EC's 43.9% morphological-only recordings.
  3. **`SB` physiological HR-zone error decomposition:** stratifies `SB` false
     negatives by objective `wfdb.processing.xqrs` heart rate (`< 50 bpm` vs. `50 to
     60 bpm` policy-disagreement zone vs. `>= 60 bpm`).

## 4. Strict Label Accounting and Paired Draw Rules

- **Zero hidden target validation labels:** every target label read during training,
  validation, calibration, or threshold selection counts inside the reported budget
  `N`, enforced programmatically by `LabelBudgetLedger`.
- **Budgets and paired replicates:** `N in {256, 1024, pool}` (`50%` adaptation pool /
  `50%` strictly disjoint evaluation holdout at natural site prevalence, no artificial
  class balancing), `K = 5` for `N = 256`, `K = 5` for `N = 1024`, `K = 3` for
  `N = pool`. Nested draws share identical evaluation holdouts per replicate `k`.
- **Statistical inference:** paired bootstrap deltas (`B = 1000`, `seed = 42`, patient
  cluster resampling when multiple ECGs per patient exist) with step-down
  Holm-Bonferroni family-wise error adjustment across the primary hypothesis family.

## 5. Gate 2 Freeze Checklist (Required Before Any `G12EC` Execution)

Before running `scripts/run_phase4_g12ec.py`:

1. Complete Phase 2 on `PTB-XL` and Phase 3 on `Chapman-Shaoxing` and `Ningbo`.
2. Fill in every frozen hyperparameter, checkpoint SHA-256, and schedule field in
   `configs/frozen_g12ec.yaml` (preserving valid JSON-subset YAML 1.2 syntax) and set
   `"status": "FROZEN"`.
3. Update this protocol header to `FROZEN` and remove all `TBD` markers.
4. Commit `PROTOCOL.md` and `configs/frozen_g12ec.yaml` on `main`, record both SHA-256
   digests in `configs/frozen_g12ec_lock.json`, and run `verify_g12ec_unlock_gate()`.
5. Execute `scripts/run_phase4_g12ec.py` strictly once and publish the exact outputs
   regardless of outcome.
