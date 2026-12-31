# Phase 4 Report: Single-Pass Locked External Evaluation on `G12EC`

This report records the pre-registered, single-pass locked external evaluation of
`ecg-shift` on the **Georgia 12-Lead ECG Challenge (`G12EC`, Emory University,
`challenge-2021 1.0.3`, CC BY 4.0)**, executed strictly once without re-tuning after
Gate 2 cryptographic freeze (`scripts/run_phase4_g12ec.py`, `exit 0`, NVIDIA L4, wall
time `11,761.5 s`).

Crucially, unlike `Chapman-Shaoxing` and `Ningbo` (which belong to `ecg-arrhythmia
1.0.0`, one of the upstream SSL pretraining corpora of `ECG-JEPA`), **`G12EC` is
strictly both SSL-unseen and label-unseen** for every evaluated model family.

## 1. Cryptographic Audit Receipt and Single-Pass Integrity

- Original single-pass execution receipt:
  [phase4_g12ec_audit_receipt.json](tables/phase4_g12ec_audit_receipt.json)
- Enriched read-only audit addendum (git HEAD, script SHA-256s, immutable saved
  prediction parquet SHA-256s, deterministic eval split digests, and output table
  hashes):
  [phase4_g12ec_audit_receipt_v2.json](tables/phase4_g12ec_audit_receipt_v2.json)
- **Completed (UTC):** `2026-12-29T05:32:57Z` (zero subsequent forward passes or model
  modifications on `G12EC`).
- **Verified `PROTOCOL.md` SHA-256:**
  `a70e9af8a0af688f8f398b2d143de7c20c7fb660ed6767f87f83b0ca4f0f1674` (exact match to
  committed `configs/frozen_g12ec_lock.json`)
- **Verified `configs/frozen_g12ec.yaml` SHA-256:**
  `e092cc59772b399a3d77385554bc9754ec93ac517073ab56fe3e564757b472a1` (exact match to
  committed `configs/frozen_g12ec_lock.json`)
- **Cohort staging & QA denominator reconciliation:** `10,344 / 10,344` headers staged
  via verified directory indexes `g1/` through `g11/`; **`10,277 / 10,344` (`99.35%`)**
  passed physical `mV` 8-lead signal QA (`67` records excluded for flat or non-finite
  channels; full QA-valid cohort demographics reported in
  [table1_cohorts_qa_valid.md](tables/table1_cohorts_qa_valid.md)). Across `114`
  replicate runs (`5,139` strictly disjoint holdout records per split), zero budget
  violations occurred.
- **LoRA `fp32` merge parity:** maximum absolute logit difference across all `26`
  `G12EC` LoRA runs (`Arm S` + `Arm B`) was **`3.81e-06`** (26x below the `1e-4` gate).

## 2. Pre-Registered Primary Hypothesis Family (`H1` to `H4`, Strictly Separated)

To eliminate multiplicity contamination from secondary comparisons, primary inference
was re-verified strictly read-only on the immutable saved prediction parquets in
[g12ec_primary_preregistered_hypotheses.md](tables/g12ec_primary_preregistered_hypotheses.md)
(cohort-consistent replicate-averaged paired bootstrap at pre-registered `B = 1,000`
plus high-resolution `B = 2,500`, `seed = 42`, step-down Holm-Bonferroni FWER across
all six pre-registered primary tests). Note that `H4` is tested explicitly against its
pre-registered non-inferiority margin **`-0.010` macro-AUROC** (reporting both the
exact one-sided 95% lower bound, the conservative two-sided 95% lower bound per ICH E9,
and the margin-shifted one-sided bootstrap p-value, which is included inside the 6-test
primary Holm family). The initial single-pass output table
`reports/tables/phase4_g12ec_hypotheses_holm.csv` (which mixed two secondary contrasts
into a 7-test superiority family and omitted `H4` from Holm) is retained unaltered for
cryptographic continuity in `phase4_g12ec_audit_receipt_v2.json` and is **superseded**
for primary and exploratory reporting by `g12ec_primary_preregistered_hypotheses.csv` and
`g12ec_exploratory_comparisons.csv` (leaving Gate 2 frozen `PROTOCOL.md` unmodified).

| Hypothesis | Test Type | Comparison (`B - A`) | Metric | Value A | Value B | Delta | 95% Two-Sided CI (1-Sided NI Low) | `p_holm` (`B=1000` / `B=2500`) | Pre-Registered Verdict |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- | :--- |
| `H1_em` | Superiority | `ecg_jepa_L1_em@0 - L0@0` | `\|CITL\|` | 1.8660 | 1.7636 | **-0.1023** | `[-0.1438, -0.0642]` | `0.00999` / `0.0040` | **Confirmed** |
| `H1_adabn` | Superiority | `xr_L1_adabn_em@0 - L0@0` | `\|CITL\|` | 2.2408 | 1.7896 | **-0.4511** | `[-0.5320, -0.2865]` | `0.00999` / `0.0040` | **Confirmed** |
| `H2_bcts` | Superiority | `ecg_jepa_L2_bcts@256 - L0@0` | `\|CITL\|` | 1.8660 | 0.4391 | **-1.4269** | `[-1.5568, -1.2753]` | `0.00999` / `0.0040` | **Confirmed** |
| `H3_256` | Superiority | `L4_arm_S@256 - L4_arm_B@256` | AUROC | 0.8966 | 0.9686 | **+0.0719** | `[+0.0673, +0.0766]` | `0.00999` / `0.0040` | **Confirmed** |
| `H3_1024` | Superiority | `L4_arm_S@1024 - L4_arm_B@1024` | AUROC | 0.9666 | 0.9718 | **+0.0052** | `[+0.0026, +0.0078]` | `0.00999` / `0.0040` | **Confirmed** |
| `H4_pool_ni` | NI (`-0.010`) | `L4_arm_S@pool - L5_ft@pool` | AUROC | 0.9725 | 0.9773 | **+0.0048** | `[+0.0026, +0.0070]` (`1s: +0.0031`) | `0.00599` / `0.0024` | **Non-inferior (Confirmed)** |

### Exploratory Post-Hoc Comparisons (Separate Holm Family, `B = 2,500`)

Full table: [g12ec_exploratory_comparisons.md](tables/g12ec_exploratory_comparisons.md).
Separating exploratory tests reveals an essential practical Pareto nuance:

- **Frozen linear probing (`L3`, `4,614` params) matches LoRA up to `N = 1,024` and
  already beats fixed-schedule `L5` at `pool`:**
  - `L4_arm_S@256 - L3_linear@256`: `delta = -0.0018` (`p_holm = 0.0984`, no LoRA
    advantage at `N = 256`).
  - `L4_arm_S@1024 - L3_linear@1024`: `delta = +0.0003` (`p_holm = 0.8669`,
    statistically indistinguishable).
  - `L4_arm_S@pool - L3_linear@pool`: `delta = +0.0007` AUROC (`p_holm = 0.8669`),
    while `L4 Arm S` pulls ahead on AUPRC (`0.8745` vs. `0.8670`), Brier (`0.0166` vs.
    `0.0183`), and ECE (`0.0072` vs. `0.0096`), and `L3` holds the lowest macro
    `|CITL|` (`0.0741`).
  - `L3_linear@pool - L5_full_ft@pool`: **`+0.0042` AUROC (`p_holm = 0.0096`)**.
- **Exploratory superiority over fixed-schedule full fine-tuning (`L5`):**
  - `L4_arm_S@pool - L5_full_ft@pool`: `+0.0048` AUROC (`p_holm = 0.0056`), `-0.2921`
    `|CITL|` (`p_holm = 0.0056`).
  - `L4_arm_S@pool - XR_L5_full_ft@pool`: `+0.0047` AUROC (`p_holm = 0.0056`).
  - *Caveat:* Because fixed-schedule `L5` ran 8 epochs without early stopping or
    post-hoc BCTS (`cal_slope = 0.47` to `0.62` across all 6 classes), a dedicated
    budget-matched fair-`L5` ablation (`85/15` internal early stopping + LR/WD sweep +
    BCTS inside `N = pool`) is evaluated separately on development cohorts (`Phase 5A`,
    never touching locked `G12EC`).

## 3. Complete `G12EC` Adaptation Ladder (`L0` to `L5`)

Full summary table:
[phase4_g12ec_ladder_summary.md](tables/phase4_g12ec_ladder_summary.md); all 114
replicates: [phase4_g12ec_replicates.md](tables/phase4_g12ec_replicates.md); per-class
metrics: [phase4_g12ec_per_class.md](tables/phase4_g12ec_per_class.md).

| Method | Budget `N` | Trainable Params | Macro-AUROC | Macro-AUPRC | Brier | ECE | `\|CITL\|` | Slope Err |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ecg_jepa_L0` | `0` | 0 | 0.9674 +/- 0.0019 | 0.8016 | 0.0405 | 0.0392 | 1.8660 | 0.3831 |
| `ecg_jepa_L1_em` | `0` | 0 | 0.9674 +/- 0.0019 | 0.8016 | 0.0383 | 0.0345 | 1.7636 | 0.3830 |
| `ecg_jepa_L2_bcts` | `256` | 7 | 0.9674 +/- 0.0019 | 0.8016 | 0.0268 | 0.0217 | 0.4391 | 0.3681 |
| `ecg_jepa_L3_linear` | `256` | 4,614 | 0.9704 +/- 0.0029 | 0.8206 | 0.0231 | 0.0155 | 0.5228 | 0.2634 |
| `ecg_jepa_L4_arm_B` | `256` | 446,982 | 0.8967 +/- 0.0130 | 0.4876 | 0.0405 | 0.0319 | 0.2535 | 0.6939 |
| `ecg_jepa_L4_arm_S` | `256` | 446,982 | 0.9686 +/- 0.0035 | 0.8206 | 0.0226 | 0.0151 | 0.5337 | 0.2654 |
| `ecg_jepa_L2_bcts` | `1024` | 7 | 0.9674 +/- 0.0019 | 0.8016 | 0.0268 | 0.0211 | 0.2117 | 0.3739 |
| `ecg_jepa_L3_linear` | `1024` | 4,614 | 0.9715 +/- 0.0037 | 0.8321 | 0.0207 | 0.0110 | 0.2101 | 0.1607 |
| `ecg_jepa_L4_arm_B` | `1024` | 446,982 | 0.9666 +/- 0.0033 | 0.7729 | 0.0232 | 0.0120 | 0.1733 | 0.1952 |
| `ecg_jepa_L4_arm_S` | `1024` | 446,982 | 0.9718 +/- 0.0031 | 0.8378 | 0.0201 | 0.0109 | 0.2981 | 0.2215 |
| `ecg_jepa_L3_linear` | `pool` | 4,614 | 0.9766 +/- 0.0011 | 0.8670 | 0.0183 | 0.0096 | **0.0741** | 0.1159 |
| `ecg_jepa_L4_arm_B` | `pool` | 446,982 | 0.9766 +/- 0.0005 | 0.8692 | 0.0170 | **0.0071** | 0.1208 | **0.1028** |
| `ecg_jepa_L4_arm_S` | `pool` | 446,982 | **0.9773 +/- 0.0003** | **0.8745** | **0.0166** | 0.0072 | 0.1087 | 0.1382 |
| `ecg_jepa_L5_full_ft` | `pool` | 85,379,334 | 0.9725 +/- 0.0002 | 0.8635 | 0.0182 | 0.0147 | 0.4008 | 0.4705 |
| `xresnet_L0` | `0` | 0 | 0.9681 +/- 0.0013 | 0.8123 | 0.0453 | 0.0456 | 2.2408 | 0.3344 |
| `xresnet_L1_adabn_em` | `0` | 0 | 0.9668 +/- 0.0013 | 0.8075 | 0.0444 | 0.0424 | 1.7896 | 0.3241 |
| `xresnet_L2_bcts` | `256` | 7 | 0.9681 +/- 0.0013 | 0.8123 | 0.0268 | 0.0181 | 0.3017 | 0.2828 |
| `xresnet_L3_linear` | `pool` | 24,582 | 0.9750 +/- 0.0002 | 0.8564 | 0.0193 | 0.0076 | 0.1193 | 0.0722 |
| `xresnet_L5_full_ft` | `pool` | 33,045,766 | 0.9726 +/- 0.0020 | 0.8560 | 0.0197 | 0.0111 | 0.2581 | 0.2869 |

![Phase 4 locked G12EC adaptation ladder](figures/phase4_g12ec_ladder.png)

![Phase 4 locked G12EC pooled reliability diagrams](figures/phase4_g12ec_reliability.png)

## 4. Pre-Specified Sensitivity Analyses on Locked `G12EC`

1. **Adult-only slice (`age >= 18`,
   [phase4_g12ec_age18_sensitivity.md](tables/phase4_g12ec_age18_sensitivity.md)):**
   Across all `26` `(method, budget)` rows (`n_eval_adult18_mean = 5,101` of `5,139`),
   `|delta_auroc| <= 0.0001`.
2. **Rhythm-annotated slice (`has_rhythm_label == 1`,
   [phase4_g12ec_rhythm_slice_sensitivity.md](tables/phase4_g12ec_rhythm_slice_sensitivity.md)):**
   Evaluating on rhythm-coded records (`n_eval_has_rhythm_mean = 2,891` of `5,139`,
   `56.2%`) raises macro-AUROC across every method (`+0.0003` to `+0.0178`; `ECG-JEPA
   L4 Arm S pool = 0.9796`), while noting a concomitant `|CITL|` shift (`0.074 ->
   0.498` for `L3 pool`) because excluding non-rhythm records alters rhythm base rates.
3. **`SB` physiological HR-zone error decomposition
   ([phase4_g12ec_sb_hr_zone.md](tables/phase4_g12ec_sb_hr_zone.md)):** Replicates the
   exact `50 to 60 bpm` policy-boundary mechanism on strictly unseen US hospital data:
   - `JEPA L0`: `88.55%` sensitivity for `< 50 bpm` (`19` FN) vs. **`2.95%` in `50 to
     60 bpm` (`626 / 645` missed = `93.57%` of all `SB` false negatives)**.
   - `JEPA L1 EM`: `50 to 60 bpm` sensitivity stays at `4.34%` (`94.05%` of all FN).
   - `JEPA L2 BCTS (256)`: lifts `50 to 60 bpm` sensitivity 15x to `44.81%`.
   - `JEPA L4 Arm S (1024)`: reaches **`100.0%` (`< 50 bpm`, `0` FN)** and **`88.84%`
     (`50 to 60 bpm`)** with `99.76%` specificity above `60 bpm`.

![Phase 4 locked G12EC SB HR-zone decomposition](figures/phase4_g12ec_sb_hr_zone.png)

## 5. Exploratory Clinical Utility and Demographic Fairness Audits (Read-Only on Saved `G12EC` Predictions)

All analyses in this section were computed strictly read-only from the immutable
single-pass `G12EC` prediction parquets without retraining or tuning on `G12EC`, are
explicitly labeled **exploratory**, and report `B = 1,000` record-clustered bootstrap
95% CIs on smooth discrimination/utility metrics. Fixed-threshold (`p >= 0.5`) and DCA
metrics use zero holdout labels (strictly honoring `N`), whereas 5-fold stratified OOF
`Sens@Spec=95%` / `Spec@Sens=90%` fit fold cutoffs on ~80% of the evaluation holdout
and are explicitly tagged (`oof_threshold_scope = eval_5fold_oof_outside_N`) as
**label-rich ROC operating-point diagnostics outside adaptation budget `N`**:

1. **Operating-point performance and multi-label alert burden
   ([clinical_operating_points.md](tables/clinical_operating_points.md),
   [clinical_alert_burden.md](tables/clinical_alert_burden.md)):**
   - Despite `0.9674` AUROC, uncalibrated `JEPA L0` achieves only `0.6456` macro-F1
     (95% CI `[0.6298, 0.6603]`) and `0.5725` sensitivity (`[0.5558, 0.5888]`) at
     `p >= 0.5` (`XResNet L0`: `0.5863` `[0.5720, 0.6002]` F1, `0.5295` `[0.5141,
     0.5459]` sensitivity), under-alerting at `0.297` alerts/ECG (`[0.286, 0.307]`)
     against `0.491` true labels/ECG (`74.52%` `[73.61%, 75.45%]` exact-match rate).
   - `L2 BCTS` (`7` params, `N = 256`) raises `JEPA` F1 to `0.7397` (`[0.7262,
     0.7517]`, `+0.094`) and `XResNet` F1 to `0.7432` (`[0.7313, 0.7553]`, `+0.157`),
     lifting exact-match rate to `81.02%` (`[80.25%, 81.76%]`).
   - `L4 Arm S (pool)` achieves the best overall exploratory operating-point balance:
     **`0.8281` F1 (`[0.8156, 0.8395]`)**, **`0.9364` label-rich 5-fold OOF
     `Sens@Spec=95%` (`[0.9274, 0.9450]`, achieved Spec `0.9497`, outside budget `N`)**,
     and **`88.39%` exact-match rate (`[87.72%, 89.05%]`)** (`0.478` alerts/ECG
     `[0.465, 0.491]`), ahead of `L3 Lin` (`0.8218` F1 `[0.8091, 0.8331]`, `0.9310`
     OOF `Sens@Spec=95%` `[0.9216, 0.9398]`) and `L5 Full FT` (`0.8245` F1 `[0.8121,
     0.8358]`, `0.9241` OOF `Sens@Spec=95%` `[0.9148, 0.9332]`). Evaluated macro
     `Sens@Spec=95%` and `Spec@Sens=90%` metrics agree between 5-fold OOF and in-sample
     evaluation within `<= 0.0021` on `G12EC` (`<= 0.0027` on `Chapman-Shaoxing`);
     bootstrap CIs on OOF metrics condition on those 5-fold OOF cutoffs.
2. **Decision Curve Analysis (Vickers & Elkin Net Benefit, exploratory,
   [clinical_decision_curves.md](tables/clinical_decision_curves.md)):**
   - On `SB` at low clinical decision thresholds (`p_t = 0.05` to `0.10`), uncalibrated
     `JEPA L0` delivers **strictly lower net benefit (`0.0777` `[0.0716, 0.0833]` at
     `p_t = 0.05`) than Treat-All (`0.1189`; gain `-0.0411`, 95% CI `[-0.0475,
     -0.0350]`; also negative at `p_t = 0.10`, gain `-0.0135` `[-0.0206, -0.0061]`)**,
     illustrating that severe miscalibration degrades clinical utility below default
     screening even when AUROC is `0.979`.
   - `L2 BCTS (N = 256)` immediately restores Net Benefit above Treat-All (`NB =
     0.1419` `[0.1335, 0.1503]` at `p_t = 0.05`, gain `+0.0231` `[+0.0223, +0.0237]`),
     and `L4 Arm S (pool)` reaches `NB = 0.1597` `[0.1511, 0.1679]` (gain `+0.0409`
     `[+0.0401, +0.0417]`) at `p_t = 0.05`, declining monotonically to `0.1450`
     `[0.1361, 0.1532]` at `p_t = 0.50` while outperforming both Treat-All and
     Treat-None across the entire `0.05` to `0.50` range.
3. **Demographic subgroup fairness (`sex` and `age_band`,
   [demographic_subgroup_fairness.md](tables/demographic_subgroup_fairness.md)):**
   - `L4 Arm S (pool)` improves point-estimate discrimination and calibration in every
     known sex and age stratum: `Female AUROC = 0.9825` (`[0.9783, 0.9866]`, `|CITL| =
     0.173`), `Male AUROC = 0.9733` (`[0.9678, 0.9782]`, `|CITL| = 0.168`), `<50 AUROC
     = 0.9715` (`[0.9518, 0.9860]`, `|CITL| = 0.357`), `50 to 69 AUROC = 0.9722`
     (`[0.9662, 0.9785]`, `|CITL| = 0.183`), and `>=70 AUROC = 0.9776` (`[0.9719,
     0.9823]`, `|CITL| = 0.196`). The small `age_band = Unknown` stratum retained in
     the CSV (mean `n = 38.2 to 43.5`) is excluded from subgroup fairness claims because
     its small positive counts yield unstable calibration estimates.
   - Descriptively, the `<50` vs. `>=70` point-estimate AUROC gap narrows from `0.0204`
     under `L0` to `0.0061` under `L4 Arm S`, although `<50`'s wider 95% CI overlaps
     `>=70` (not statistically significant). Residual `<50` `|CITL|` (`0.357` vs.
     `0.183` in `50 to 69`) is descriptive and consistent with lower arrhythmia
     prevalence and smaller positive counts in younger patients. Single-stratum
     percentile CIs are reported for `Macro-AUROC` only and omitted for nonnegative
     plug-in `|CITL|` and `ECE` to avoid finite-sample Jensen bias near zero.

![Exploratory Decision Curve Analysis on Locked G12EC](figures/g12ec_decision_curves.png)

![Exploratory Demographic Subgroup Fairness on Locked G12EC](figures/g12ec_subgroup_fairness.png)
