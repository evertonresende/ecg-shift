# Separating Label-Policy Shift from Acquisition Shift in Cross-Hospital 12-Lead Electrocardiography Under Strict Label-Budgeted Adaptation

**Benchmark & Technical Manuscript (`ecg-shift`)**  
**Notice:** *Research and engineering benchmark only. Not a medical device and not for
clinical diagnosis, triage, or patient care.*

---

## Abstract

**Background:** Deep learning models for 12-lead electrocardiography (ECG) routinely
achieve high internal discrimination yet fail unexpectedly when deployed across
hospitals. Whether external degradation stems primarily from waveform/hardware signal
shift or from divergent institutional labeling policies remains poorly quantified, and
domain adaptation benchmarks frequently leak hidden target validation labels outside
reported few-shot budgets.

**Methods:** We audited **82,293 clinical 12-lead ECGs** across five hospital cohorts
spanning three continents: `PTB-XL` (Germany, `n = 21,799`, source), `Chapman-Shaoxing`
(`n = 10,246`, primary development target) and `Ningbo` (`n = 34,904`, label-policy
diagnostic cohort) in China, `G12EC` (United States, `n = 10,344`, cryptographically
locked single-pass external test), and a deterministic `5,000`-subject `MIMIC-IV-ECG`
subset (United States, ODbL v1.0, strictly non-training). All models ingest the same 8
independent leads (`I, II, V1-V6`) selected strictly by normalized `sig_name` in
physical millivolts (`mV`, `250 Hz`, zero per-record z-scoring). We evaluate a strictly
label-accounted adaptation ladder (`L0` source-only, `L1` inductive label-free Saerens
EM / AdaBN, `L2` 7-parameter BCTS, `L3` frozen-feature linear probe, `L4` two-arm LoRA
`Arm S` vs. `Arm B` merged in `fp32`, and `L5` full fine-tuning at `pool`) across
budgets `N in {0, 256, 1024, pool}` enforced by `LabelBudgetLedger` with zero hidden
target validation splits.

**Results:** Cross-hospital ECG shift is dominated by calibration collapse from
label-policy divergence rather than waveform feature failure. Objective heart-rate
auditing (`wfdb.processing.xqrs`, validated on `4,995` `MIMIC-IV-ECG` subjects:
Spearman `rho = 0.9806`, median AE `0.52 bpm`) proves a ~7 bpm annotation-boundary
shift on Sinus Bradycardia (`SB`: `PTB-XL` median `48.5 bpm` vs. `55.8-55.9 bpm` in
China), explaining **`93.6%` (`G12EC`) to `96.0%` (`Chapman-Shaoxing`)** of zero-shot
`SB` false negatives inside `50-60 bpm` despite `0.979-0.992` zero-shot `SB` AUROC.
On the cryptographically locked, strictly **SSL-unseen** `G12EC` cohort (`n = 10,277`
QA-valid), all four pre-registered hypotheses were confirmed (6-test primary
Holm-Bonferroni family, `B = 1,000 / 2,500`): `H1` inductive `L1` modestly reduced
`|CITL|` (`-0.102` EM, `-0.451` AdaBN+EM; `p_holm = 0.0040`), `H2` 7-parameter `L2
BCTS` at `N = 256` cut `|CITL|` 4.2x (`1.866 -> 0.439`; `p_holm = 0.0040`), `H3`
source-initialized `L4 Arm S` beat backbone-direct `Arm B` (`+0.0719` AUROC at `N =
256`, `+0.0052` at `N = 1,024`; `p_holm = 0.0040`), and `H4` `L4 Arm S` (`446,982`
params, `0.52%` of encoder, `fp32` merge diff `<= 3.81e-06`) was confirmed non-inferior
to `85.4M`-param `L5` full fine-tuning against margin `-0.010` (`delta = +0.0048`, 95%
two-sided CI `[+0.0026, +0.0070]`, `p_holm = 0.0024`). Exploratory analyses reveal an actionable Pareto frontier (`L2 -> L3 -> L4`):
frozen-feature `L3 Linear` (`4,614` params) matches `L4 Arm S` on AUROC across `N =
256`, `N = 1,024`, and `N = pool` (`p_holm = 0.098 / 0.867 / 0.867`), achieves the
lowest `|CITL|` at `pool` (`0.0741` vs. `0.1087`), and already beats fixed-schedule
`L5` (`+0.0042` AUROC, `p_holm = 0.0096`), whereas `L4 Arm S` leads at `pool` in
AUPRC (`0.8745`), Brier (`0.0166`), F1 (`0.8281`, 95% CI `[0.8156, 0.8395]`), and
label-rich 5-fold out-of-fold `Sens@Spec=95%` (evaluated on the holdout outside
budget `N`: `0.9364`, 95% CI `[0.9274, 0.9450]`, achieved Spec `0.9497`). Exploratory
Decision Curve Analysis with `B = 1,000` record-clustered bootstrap 95% CIs further
shows zero-shot `L0` yields strictly lower Net Benefit than Treat-All on `SB` at low
decision thresholds (`p_t = 0.05`: `NB = 0.0777` `[0.0716, 0.0833]` vs. `Treat All =
0.1189`, gain `-0.0411` `[-0.0475, -0.0350]`), immediately reversed above Treat-All by
`L2 BCTS` (`NB = 0.1419` `[0.1335, 0.1503]`) and maximized by `L4 Arm S` (`NB = 0.1597`
`[0.1511, 0.1679]` at `p_t = 0.05`, declining to `0.1450` `[0.1361, 0.1532]` at
`p_t = 0.50`). Post-lock development-cohort extensions confirm that `L5_fair_es_bcts` (budget-matched
`85/15` early stopping + LR/WD grid + post-hoc `BCTS`) significantly rescues `L5`
calibration relative to fixed-schedule `L5_fixed_8ep` (`p_holm = 0.012`; early stopping
alone worsens `|CITL|`, with descriptive raw-to-BCTS drops of `-0.4935` and `-0.7370`),
yet 191x-smaller `L4 Arm S` maintains AUROC parity (`Chapman`: `L4_fixed` `0.9918`
`p_holm = 0.104`, `L4_es_bcts` `0.9914` `p_holm = 0.486` vs. `0.9905`; `Ningbo` `K = 1`:
`L4_es_bcts` `0.9941` vs. `0.9921`, `p_holm = 0.749`), and 3-seed training across 3
architectures (including 0.92M-param 100% SSL-unseen `InceptionTime1D`) proves mean
calibration collapse and 7-parameter `BCTS` rescue (3.3x to 11.7x `|CITL|` reduction)
are architecture-invariant.

**Conclusions:** Safe cross-hospital ECG deployment requires separating label-policy
shift from acquisition shift, auditing subgroup calibration and clinical net benefit
rather than AUROC alone, and prioritizing lightweight recalibration (`L2 BCTS`) and
parameter-efficient source-initialized adaptation (`L3`/`L4 Arm S`) over unregularized
full fine-tuning.

---

## 1. Introduction

Machine learning models for 12-lead ECG interpretation routinely exceed `0.95` AUROC
on held-out splits from their source institution, yet external hospital validation
frequently exposes severe probability miscalibration, silent lead-order bugs, and
unexpected per-class failure modes. Prior ECG transfer benchmarks typically conflate
three distinct mechanisms:

1. **Acquisition and hardware shift:** regional mains interference (`50 Hz` vs. `60 Hz`),
   analog-to-digital converter (ADC) quantization gain (`200` vs. `1000 ADU/mV`),
   bandwidth filtering, and non-canonical channel ordering.
2. **Hospital label-policy and taxonomy shift:** institutional differences in clinical
   cutoffs (for example, Sinus Bradycardia annotated near `< 50 bpm` vs. strictly
   `< 60 bpm`), rhythm-label completeness, and upstream SNOMED-CT mapping collapses.
3. **Unaccounted adaptation leakage:** few-shot domain adaptation comparisons that tune
   hyperparameters, early stopping, or calibration on uncounted target validation splits.

`ecg-shift` addresses these three gaps simultaneously through a clean-room MIT / CC BY
4.0 benchmark featuring: (i) forensic multi-hospital data and spectral auditing across
`82,293` ECGs, (ii) strictly budget-accounted adaptation (`L0` to `L5`) validated via a
cryptographically locked single-pass external test on **SSL-unseen** `G12EC`, and (iii)
TRIPOD+AI clinical utility (Decision Curve Analysis, operating points, alert burden)
and demographic fairness audits. A complementary standalone engineering study validating
lossless `wfdb` v7 FLAC format `516` storage (`MIT-LCP/wfdb-python#1090`) is reported
separately in [track_b_wfdb_flac_report.md](track_b_wfdb_flac_report.md).

---

## 2. Methods

### 2.1 Multi-Hospital Cohorts, QA Policy, and Licensing Isolation

Five public PhysioNet cohorts (`82,293` records) were audited (raw demographics in
[table1_cohorts.md](tables/table1_cohorts.md); QA-valid demographics in
[table1_cohorts_qa_valid.md](tables/table1_cohorts_qa_valid.md)):

- **Source (`PTB-XL 1.0.3`, Germany, CC BY 4.0):** `21,799` records (`21,798` QA-valid;
  folds 1 to 8 train `n = 17,417`, fold 9 val `n = 2,183`, fold 10 internal test
  `n = 2,198`). Rhythm SCP codes are parsed strictly by key presence (never filtering
  `likelihood > 0`, as PTB-XL encodes rhythm labels with `likelihood = 0.0`).
- **Primary development target (`Chapman-Shaoxing`, China, `ecg-arrhythmia 1.0.0`,
  `JS00001..JS10646`, CC BY 4.0):** `10,246` valid headers (`10,231` QA-valid), all 6
  primary classes valid. **SSL-seen** during upstream `ECG-JEPA` pretraining.
- **Label-policy diagnostic cohort (`Ningbo`, China, `ecg-arrhythmia 1.0.0`,
  `JS10647..JS45551`, CC BY 4.0):** `34,904` valid headers (`33,328` QA-valid; `1,576`
  excluded due to flat/zero precordial leads, enriched for pediatric limb-only captures:
  median age `12.0` years, `56.5%` `< 18`, `44.7%` `STach`;
  [ningbo_qa_exclusion_sensitivity.md](tables/ningbo_qa_exclusion_sensitivity.md)).
  Because `Ningbo` records `0` raw `AF` (`164889003`) and `7,615` `AFL` (`164890007`),
  `AF` is strictly masked (`mask_AF = 0`) and evaluated via composite `af_or_afl`.
  **SSL-seen** for `ECG-JEPA`.
- **Locked external test (`G12EC`, United States, `challenge-2021 1.0.3`, CC BY 4.0):**
  `10,344` headers recovered via authoritative `g1/`..`g11/` directory indexes
  (`10,277` QA-valid, `67` excluded). **Strictly SSL-unseen and label-unseen** for all
  models; never touched for tuning, early stopping, or calibration choices.
- **Non-training diagnostic cohort (`MIMIC-IV-ECG 1.0`, United States, ODbL v1.0):**
  Deterministic `5,000`-subject subset (`seed = 42`, earliest study per unique
  `subject_id`). Strictly excluded from model training and published weights to keep
  all released checkpoints 100% CC BY 4.0.

### 2.2 Canonical Waveform Standardization and Signal Forensics

Every record is loaded via `wfdb` v7 (`wfdb.read_record(..., layout="uniform")`),
reordered strictly by normalized channel name (`sig_name`, never numeric index),
asserted to carry physical units `mV` without per-record z-scoring, resampled to
`250 Hz` (`2,500` samples) via `scipy.signal.resample_poly(..., padtype="line")`, and
screened for finite non-flat signals (`std > 1e-6 mV`) across all 8 independent leads
(`I, II, V1, V2, V3, V4, V5, V6`). Five upstream data defects were detected and handled
programmatically: (1) `aVF`/`aVL` inversion in **5,000 / 5,000 (100.0%)** audited
`MIMIC-IV-ECG` records, (2) uppercase `AVR`/`AVL`/`AVF` aliases in `PTB-XL`, (3) two
corrupted `.hea` files in `ecg-arrhythmia 1.0.0`, (4) off-by-one `RECORDS` boundary
stems in `G12EC`, and (5) upstream collapse of `LAFB`/`LPFB` into SNOMED `164909002`
(`LBBB`) in `ecg-arrhythmia 1.0.0/ConditionNames_SNOMED-CT.csv`.

### 2.3 Clean-Room Architectures and Strictly Label-Accounted Adaptation Ladder

All model code is clean-room MIT without GPL-3.0 dependencies: `XResNet1D101` (`33.0M`
params, 100% SSL-unseen), `InceptionTime1D` (`0.92M`-param multi-scale 1D CNN, 100%
SSL-unseen, evaluated across 3 seeds in Section 3.5), and `ECG-JEPA` (`85.4M`-param ViT
encoder from `sehunfromdaegu/ECG_JEPA` commit `d937ad2c`, MIT, pinned SHA-256
`61334869f905a7d6de32bc573c60024eaf6efba7c35c0e45fc2ea7d52b6ff66e`, `0.00e+00` numerical
parity against upstream).

For every target cohort, deterministic 50/50 adaptation-pool / evaluation-holdout
splits (`generate_paired_target_draws`, `seed = 42`, `K = 5` at `N = 256` and
`N = 1,024`, `K = 3` at `N = pool`) enforce exact label accounting via
`LabelBudgetLedger`:

- **`L0` (`N = 0`):** untouched source model evaluated zero-shot.
- **`L1` (`N = 0`):** inductive `Saerens EM` prior shift and (for CNNs) `AdaBN`, fit
  strictly on the disjoint unlabeled adaptation pool.
- **`L2` (`N in {256, 1024, pool}`):** Bias-Corrected Temperature Scaling (`BCTS`,
  `C + 1 = 7` parameters: 1 shared temperature + 6 class biases, `l2_reg = 1e-4`).
- **`L3`:** linear classification head re-trained on cached frozen source features.
- **`L4`:** two-arm LoRA (`r = 8, alpha = 16, dropout = 0.05`, `target_modules =
  ["qkv", "proj"]`, `446,982` trainable params = `0.52%` of encoder) comparing
  source-initialized **`Arm S`** vs. backbone-direct **`Arm B`**, merged in `fp32`
  via `merge_and_unload(safe_merge=True)` with mandatory numerical parity check
  (`<= 1e-4`).
- **`L5` (`pool` only):** full end-to-end fine-tuning of all weights.

### 2.4 Gate 2 Freeze, Statistical Inference, and Clinical Utility

Before touching `G12EC`, [PROTOCOL.md](../PROTOCOL.md) and
[configs/frozen_g12ec.yaml](../configs/frozen_g12ec.yaml) were cryptographically locked
in [configs/frozen_g12ec_lock.json](../configs/frozen_g12ec_lock.json) and verified by
`verify_g12ec_unlock_gate()`. Primary endpoints are Macro-AUROC and Van Calster
calibration (`|CITL|` and calibration slope). Statistical inference uses
cohort-consistent replicate-averaged paired bootstrap (`B = 1,000` pre-registered plus
`B = 2,500` resolution check, `seed = 42`), with step-down Holm-Bonferroni FWER across
the strictly separated 6-test primary family (`H1_em`, `H1_adabn`, `H2_bcts`, `H3_256`,
`H3_1024`, and exact margin-shifted `-0.010` non-inferiority `H4_pool_ni`). Post-hoc
exploratory evaluations (separate Holm family, Decision Curve Analysis Net Benefit,
fixed-threshold `p >= 0.5` operating points and multi-label alert burden, label-rich
5-fold stratified out-of-fold iso-specificity/sensitivity ROC diagnostics outside
budget `N`, and sex/age subgroup fairness with `B = 1,000` cohort-consistent cluster
bootstrap 95% CIs on smooth discrimination/utility metrics and point estimates on
nonnegative calibration functionals) were computed strictly read-only on the immutable
saved prediction parquets.

---

## 3. Results

### 3.1 Spectral, Physiological, and Forensic Shift Diagnostics

1. **Acquisition fingerprints persist in both spectra and embeddings:** Welch PSD
   (`n = 2,293` records) cleanly separates regional mains (`50 Hz` in China vs. `60 Hz`
   in US `G12EC` and `60 Hz` notch in `81.2%` of `MIMIC-IV-ECG`), and a 5-fold frozen
   4-hospital linear site probe (`n = 4,000`, chance `25%`) identifies hospital origin
   at **`68.3%` accuracy (`0.8917` OvR AUROC)** for `ECG-JEPA (SSL)`, **`66.5%`
   (`0.8824`)** for `ECG-JEPA (FT)`, and **`62.9%` (`0.8471`)** for `XResNet1D101`.
2. **Objective heart-rate proof of `SB` label-policy shift:** Validated `xqrs` heart
   rate (`4,995` `MIMIC-IV-ECG` subjects: Spearman `rho = 0.9806`, median AE `0.52 bpm`)
   shows `PTB-XL` labels `SB` at median `48.5 bpm` (leaving `16.30%` of `NSR` below
   `60 bpm`), whereas `Chapman-Shaoxing` (`55.8 bpm`) and `Ningbo` (`55.9 bpm`) enforce
   `< 60 bpm` strictly (`< 1.3%` of `NSR` below `60 bpm`).
3. **Forensic explanation of `Chapman-Shaoxing` `LBBB` anomaly:** Upstream mapping of
   `LFBBB` (LAFB) and `LBBBB` (LPFB) onto SNOMED `164909002` caused `34 / 205` (`16.6%`)
   physiologically impossible `LBBB + RBBB` co-labels exclusively in `Chapman-Shaoxing`
   (vs. `0.0%` in `PTB-XL`, `Ningbo`, and `G12EC`), explaining 100% of the zero-shot
   `Chapman` `LBBB` AUROC drop (`0.810` vs. `0.994` on `Ningbo` and `0.972` on `G12EC`).

### 3.2 Source Baselines and Development Adaptation (`PTB-XL`, `Chapman-Shaoxing`, `Ningbo`)

On `PTB-XL` internal fold 10 (`n = 2,198`), `ECG-JEPA (FT)` (`0.9861` AUROC) and frozen
`ECG-JEPA (SSL+LP)` (`0.9860`, `ECE = 0.0074`, `|CITL| = 0.2004`) exceed clean-room
`XResNet1D101` (`0.9829`, `+0.0033`, `p = 0.0040`). Zero-shot transfer preserves high
ranking (`0.955 to 0.987` macro-AUROC) while suffering catastrophic `SB` calibration
collapse (`CITL = +5.26` to `+7.83`, `ECE = 0.32 to 0.36`). Across `176` budget-accounted
runs on `Chapman-Shaoxing` and `Ningbo` ([phase3_report.md](phase3_report.md)):

- `L1 Saerens EM` solves pure prevalence shift (`STach` `CITL +1.71 -> +0.22`) but
  degrades global `|CITL|` under severe concept/taxonomy shift (`+0.231` on `Chapman`).
- `L2 BCTS` (`7` params, `N = 256`) slashes `|CITL|` 4.8x on `Chapman` (`2.501 ->
  0.523`) and 4.4x to 7.6x on `Ningbo`, lifting `50 to 60 bpm` `SB` sensitivity 49x
  (`1.90% -> 92.63%`).
- `L4 Arm S` outperforms `Arm B` by `+0.058` to `+0.091` AUROC at `N = 256`, preserves
  and improves masked `Ningbo af_or_afl` (`0.9747 -> 0.9892`) with zero target `AF`
  labels, and matches or exceeds `L5 Full FT` at `pool` (`0.9920` vs. `0.9908` on
  `Chapman`; `0.9929` vs. `0.9916` on `Ningbo`) with 2.6x to 3.2x lower `|CITL|`.

### 3.3 Single-Pass Locked External Evaluation on Strictly SSL-Unseen `G12EC`

On `G12EC` (`n = 10,277` QA-valid, `114` runs, zero budget violations, max LoRA `fp32`
merge diff `3.81e-06`), **every pre-registered primary hypothesis (`H1` to `H4`) was
confirmed** ([g12ec_primary_preregistered_hypotheses.md](tables/g12ec_primary_preregistered_hypotheses.md)):

- `H1`: `L1` reduced `|CITL|` modestly under moderate US prior shift (`-0.1023` EM,
  `-0.4511` AdaBN+EM; `p_holm = 0.0040`).
- `H2`: `L2 BCTS` (`N = 256`, `7` params) reduced `|CITL|` by **`-1.4269`**
  (`1.8660 -> 0.4391`, `p_holm = 0.0040`).
- `H3`: `L4 Arm S` beat `Arm B` by **`+0.0719` AUROC** at `N = 256` and **`+0.0052`**
  at `N = 1,024` (`p_holm = 0.0040`).
- `H4`: `L4 Arm S` (`0.9773` AUROC, `|CITL| = 0.1087`) was **confirmed non-inferior**
  to `85.4M`-param `L5 Full FT` (`0.9725`, `|CITL| = 0.4008`) against margin `-0.010`
  (`delta = +0.0048`, 95% two-sided CI `[+0.0026, +0.0070]`, 1-sided lower bound
  `+0.0031`, `p_holm = 0.0024`).
- **Mechanism replication:** `93.57%` (`626 / 645`) of `JEPA L0` `SB` false negatives
  occurred inside `50 to 60 bpm` (`2.95%` sensitivity vs. `88.55%` below `50 bpm`);
  `L4 Arm S (1024)` restored `100.0%` (`< 50 bpm`) and `88.84%` (`50 to 60 bpm`) with
  `99.76%` specificity above `60 bpm`.

### 3.4 Clinical Utility, Pareto Frontier, and Demographic Fairness (Exploratory)

All exploratory clinical and fairness tables report `B = 1,000` cohort-consistent
cluster bootstrap 95% CIs (record-clustered on `Chapman-Shaoxing` and `G12EC`;
patient-clustered on `PTB-XL`) computed strictly read-only on the immutable saved
prediction parquets. Fixed-threshold (`p >= 0.5`) metrics and Decision Curve Analysis
strictly honor adaptation budget `N` (zero holdout labels read). By contrast, 5-fold
stratified out-of-fold (OOF) `Sens@Spec=95%` and `Spec@Sens=90%` learn fold thresholds
on ~80% of the evaluation holdout (~`4,111` labels on `G12EC`) and are explicitly
flagged (`oof_threshold_scope = eval_5fold_oof_outside_N`) as **label-rich ROC
operating-point diagnostics outside adaptation budget `N`** (bootstrap CIs condition
on those 5-fold OOF cutoffs):

- **Pareto frontier across budgets (`L2 -> L3 -> L4`):** On `G12EC`, frozen-feature
  `L3 Linear` (`4,614` params) matches `L4 Arm S` on AUROC across `N = 256` (`0.9704`
  vs. `0.9686`, `p_holm = 0.098`), `N = 1,024` (`0.9715` vs. `0.9718`, `p_holm =
  0.867`), and `N = pool` (`0.9766` vs. `0.9773`, `p_holm = 0.867`), achieves the
  lowest `pool` `|CITL|` (`0.0741` vs. `0.1087`), and beats fixed-schedule `L5`
  (`+0.0042`, `p_holm = 0.0096`), whereas `L4 Arm S` leads at `pool` in AUPRC
  (`0.8745`), Brier (`0.0166`), F1 (`0.8281`, 95% CI `[0.8156, 0.8395]` vs. `L3`
  `0.8218` `[0.8091, 0.8331]`), exact-match rate (`88.39%` `[87.72%, 89.05%]`), and
  label-rich 5-fold OOF `Sens@Spec=95%` (`0.9364` `[0.9274, 0.9450]`, achieved Spec
  `0.9497`, vs. `L0` `0.8910` `[0.8799, 0.9012]` and `L5` `0.9241` `[0.9148, 0.9332]`;
  [clinical_operating_points.md](tables/clinical_operating_points.md),
  [clinical_alert_burden.md](tables/clinical_alert_burden.md)). Across all rows,
  evaluated `Sens@Spec=95%` and `Spec@Sens=90%` macro metrics agree between 5-fold OOF
  and in-sample evaluation within `<= 0.0021` on `G12EC` (`<= 0.0027` on
  `Chapman-Shaoxing`).
- **Decision Curve Analysis (Net Benefit, exploratory):** On `G12EC` `SB` at low
  decision thresholds (`p_t = 0.05` to `0.10`), zero-shot `JEPA L0` yields **strictly
  lower Net Benefit than Treat-All** (`p_t = 0.05`: `NB = 0.0777` `[0.0716, 0.0833]`
  vs. `Treat All = 0.1189`, gain `-0.0411` `[-0.0475, -0.0350]`; `p_t = 0.10`: gain
  `-0.0135` `[-0.0206, -0.0061]`). `L2 BCTS (N = 256)` immediately restores Net
  Benefit above Treat-All (`p_t = 0.05`: `NB = 0.1419` `[0.1335, 0.1503]`, gain
  `+0.0231` `[+0.0223, +0.0237]`), and `L4 Arm S (pool)` achieves `NB = 0.1597`
  `[0.1511, 0.1679]` (gain `+0.0409` `[+0.0401, +0.0417]`) at `p_t = 0.05`, declining
  monotonically to `0.1450` `[0.1361, 0.1532]` at `p_t = 0.50` while outperforming
  both Treat-All and Treat-None across the full threshold range
  ([g12ec_decision_curves.png](figures/g12ec_decision_curves.png)).
- **Subgroup fairness (`sex` and `age_band`):** `L4 Arm S` improves point-estimate
  discrimination and calibration in every known sex and age stratum (`Female AUROC =
  0.9825` `[0.9783, 0.9866]`, `|CITL| = 0.173`; `Male AUROC = 0.9733` `[0.9678,
  0.9782]`, `|CITL| = 0.168`; `<50 AUROC = 0.9715` `[0.9518, 0.9860]`, `|CITL| = 0.357`;
  `50 to 69 AUROC = 0.9722` `[0.9662, 0.9785]`, `|CITL| = 0.183`; `>=70 AUROC = 0.9776`
  `[0.9719, 0.9823]`, `|CITL| = 0.196`; the small `age_band = Unknown` stratum in
  `demographic_subgroup_fairness.csv`, mean `n = 38.2 to 43.5`, is excluded from
  fairness claims due to unstable small-sample calibration estimates). Descriptively,
  the `<50` vs. `>=70`
  point-estimate AUROC gap narrows from `0.0204` (`L0`) to `0.0061` (`L4 Arm S`),
  although `<50`'s wider 95% CI overlaps `>=70` (not statistically significant), and
  higher residual `<50` `|CITL|` is descriptive and consistent with lower arrhythmia
  prevalence and smaller positive counts in younger adults rather than an established
  causal mechanism ([g12ec_subgroup_fairness.png](figures/g12ec_subgroup_fairness.png)).
  Single-stratum percentile bootstrap CIs are deliberately reported for `Macro-AUROC`
  only and omitted for nonnegative plug-in calibration functionals (`|CITL|`, `ECE`),
  whose nonparametric bootstrap distributions exhibit systematic upward Jensen bias
  near zero (formal `|CITL|` uncertainty is evaluated on paired method deltas in §3.3).

### 3.5 Post-Lock Supplementary Extensions on Development Cohorts (Fair `L5` + Multi-Seed 3-Architecture)

Without ever touching locked `G12EC`, we ran two complementary development-cohort
experiments ([phase5_mit_upgrades_report.md](phase5_mit_upgrades_report.md)):

1. **Budget-Matched Fair `L5` (`85/15` internal early stopping + 3-config LR/WD grid +
   post-hoc `BCTS`) vs. `L4 Arm S (+ BCTS)` and `L3`
   ([phase5a_fair_l5_summary.md](tables/phase5a_fair_l5_summary.md),
   [phase5a_fair_l5_bootstrap.md](tables/phase5a_fair_l5_bootstrap.md)):**
   - Reserving `15%` of `N = pool` strictly inside `LabelBudgetLedger` (`n_labels_spent
     == pool_n`; note that `L5` intentionally received a larger search budget of 3
     configs x 12 to 20 epochs vs. 1 config x 10 epochs for `L4`, and post-hoc `BCTS`
     reused that same `15%` internal validation split) shows that `85/15` early stopping
     + LR/WD grid *alone* (`L5_fair_es` raw) actually worsens `|CITL|` relative to
     `L5_fixed_8ep` on both `Chapman-Shaoxing` (`0.6821 -> 0.8140`) and `Ningbo`
     (`0.9636 -> 1.0582`). Pairing that regime with 7-parameter **post-hoc `BCTS`**
     (`L5_fair_es_bcts`; `T = 1.53 to 1.80` on `Chapman`, `1.30` on `Ningbo`) drives the
     entire calibration rescue: against the bootstrapped `L5_fixed_8ep` baseline,
     `L5_fair_es_bcts` reduces `|CITL|` by `-0.3616` (`0.6821 -> 0.3205`, `p_holm =
     0.012`) and `|Slope - 1|` 3.0x (`0.4149 -> 0.1366`) on `Chapman-Shaoxing` (`K = 3`),
     and by `-0.6425` (`0.9636 -> 0.3212`, `p_holm = 0.012`; `|Slope - 1|` 6.8x,
     `0.4879 -> 0.0714`) on `Ningbo` (`K = 1`); descriptively within the fair ES arm
     (`L5_fair_es` raw -> `L5_fair_es_bcts`, unbootstrapped), `BCTS` lowers `|CITL|` by
     `-0.4935` (`Chapman`) and `-0.7370` (`Ningbo`) and slope error 3.16x (`0.4316 ->
     0.1366`) and 3.57x (`0.2550 -> 0.0714`).
   - Even against this generously tuned `L5 + BCTS` ceiling, 191x-smaller `L4 Arm S`
     (`446,982` params, IEEE-754 `fp32` merge diff `<= 7.63e-06`) maintains AUROC parity
     on `Chapman` (`L4_arm_S_fixed` `0.9918` vs. `0.9905`: `delta = +0.0013`, unadjusted
     95% CI `[+0.0002, +0.0025]`, `p_raw = 0.026`, **non-significant after Holm
     correction `p_holm = 0.104`**; `L4_arm_S_es_bcts` `0.9914` vs. `0.9905`: `delta =
     +0.0008`, `p_raw = 0.162`, `p_holm = 0.486`) and on `Ningbo` `K = 1`
     (`L4_arm_S_es_bcts` `0.9941` vs. `0.9921`, `delta = +0.0020`, `p_raw = 0.150`,
     `p_holm = 0.749`), while achieving the lowest slope error on `Chapman` (`0.0782` vs.
     `0.1366`).
   - On `Chapman-Shaoxing` (where upstream `LAFB/LPFB -> LBBB` taxonomy collapse
     requires feature-space re-alignment), `L3 Linear` trails `L5_fair_es_bcts` by
     `-0.0043` AUROC (`p_holm = 0.012`), `L4_arm_S_fixed` by `-0.0055`, and
     `L4_arm_S_es_bcts` by `-0.0051`, identifying precisely
     when backbone LoRA adaptation adds representation value over a frozen head. On the
     single `Ningbo` `K = 1` draw (`N = 16,664`, point estimate without replicate
     variance), 100% SSL-unseen `XResNet1D101` with Fair ES+BCTS reaches `0.9942` AUROC
     and `|CITL| = 0.1964`, comparable to `ECG-JEPA L4` (`0.9941`).
   ![Budget-Matched Fair L5 Full FT Ablation on Chapman-Shaoxing](figures/phase5a_fair_l5_ablation.png)
2. **Multi-Seed `PTB-XL` Source Training (`S = 3` Seeds: `42, 137, 2026`) Across 3
   Architectures Including 100% SSL-Unseen `InceptionTime1D`
   ([phase5b_multiseed_summary.md](tables/phase5b_multiseed_summary.md)):**
   - Across `9` source checkpoints, internal `PTB-XL` fold-10 variance is minimal:
     `ECG-JEPA FT` (`0.9858 +/- 0.0002`), `XResNet1D101` (`0.9833 +/- 0.0005`), and
     compact `0.92M`-param `InceptionTime1D` (`0.9811 +/- 0.0013`, 93x smaller than
     `ECG-JEPA`).
   - Zero-shot `L0` calibration collapse (`|CITL| = 1.67 to 2.39`), `L1` failure on
     `Chapman`, and universal 7-parameter `L2 BCTS (N = 256)` mean `|CITL|` rescue
     (**3.3x to 11.7x** reduction) replicate across every architecture and all 3 seeds,
     including both 100% SSL-unseen CNNs (descriptive cross-seed `|CITL|` SD ratios are
     `1.10x to 15.1x`, though with `S = 3` seeds and `df = 2`, variance ratios are not
     statistically distinguishable from `1.0`).
   - Directly quantifying SSL exposure asymmetry on `Ningbo`, `ECG-JEPA L0` starts
     `+0.0108` AUROC above SSL-unseen `XResNet1D101` (`0.9867` vs. `0.9759`), but
     target adaptation at `N = pool` narrows the gap to `0.0014` (`0.9935` vs. `0.9921`
     `L3`), while compact `InceptionTime1D L3` achieves the lowest adapted `|CITL|` on
     both `Chapman` (`0.1685`) and `Ningbo` (`0.1354`).
   ![Phase 5B Multi-Seed Source Training Across 3 Model Families](figures/phase5b_multiseed_3arch.png)

---

## 4. Discussion

Our empirical findings challenge two common assumptions in clinical ECG machine
learning: (1) that AUROC stability implies safe cross-hospital transfer, and (2) that
unregularized full fine-tuning is the default ceiling for target adaptation. Even on a
completely unseen US hospital (`G12EC`), zero-shot discrimination remains high (`0.967
to 0.968`) while probability calibration breaks catastrophically, yielding lower
exploratory Net Benefit than Treat-All at low decision thresholds (`p_t = 0.05` to
`0.10`), because institutional cutoffs shift (`SB` `50 to 60 bpm`). Conversely, fixed-budget full fine-tuning (`85.4M` params)
systematically overfits calibration slope (`0.47 to 0.62`); even after rescuing `L5`
calibration with budget-matched `85/15` early stopping, LR/WD selection, and post-hoc
`BCTS`, a tiered clinical deployment workflow (**`L2 BCTS` at `N = 256` -> frozen `L3
Linear` at `N = 256 to 1,024` -> source-initialized `L4 Arm S (+ BCTS)` when taxonomy
shift or high precision-recall warrants backbone adaptation**) delivers the best
discrimination-calibration Pareto frontier while updating `<= 0.52%` of encoder weights.

---

## 5. Limitations

We explicitly document six methodological limitations to support transparent appraisal:

1. **SSL Pretraining Exposure Asymmetry (`Chapman-Shaoxing` / `Ningbo` vs. `G12EC`):**
   Upstream `ECG-JEPA` (`multiblock_epoch100.pth`) was pretrained self-supervised on
   `ecg-arrhythmia 1.0.0` (`Chapman-Shaoxing` + `Ningbo`) and `CODE-15%`. Therefore,
   only `G12EC` (and `MIMIC-IV-ECG`) represent strictly SSL-unseen external cohorts for
   `ECG-JEPA`, whereas `XResNet1D101` and `InceptionTime1D` are 100% SSL-unseen across
   all target hospitals.
2. **Absence of Upstream Patient Identifiers in `Chapman`, `Ningbo`, and `G12EC`:**
   Unlike `PTB-XL` (`patient_id`) and `MIMIC-IV-ECG` (`subject_id`), PhysioNet headers
   for `ecg-arrhythmia 1.0.0` and `G12EC` do not publish de-identified patient IDs;
   consequently, `patient_id` defaults to `record_id`, making splits and cluster
   bootstraps record-level on those three sites. Unrecorded repeat ECGs from the same
   patient could slightly narrow bootstrap confidence intervals.
3. **Conditional Bootstrap Variance and Phase 5B Archival Scope:** Cohort-consistent
   paired bootstrap resamples evaluation clusters while holding source weights and
   adaptation draws fixed; it captures test-sampling uncertainty cleanly, while
   source-initialization variance is quantified independently across 3 seeds x 3 model
   families in Section 3.5 (`PTB-XL` test AUROC SD `0.0002 to 0.0013`). Four of the 9
   supplementary Phase 5B multi-seed checkpoints (`XResNet1D101` and `ECG-JEPA FT` seeds
   `137` and `2026`) and Phase 5B per-record predictions were not archived from ephemeral
   Colab NVMe (summary tables, per-run rows, and historical SHA-256 digests are preserved
   in `reports/tables/phase5b_multiseed_*`), whereas all 3 canonical Phase 2 `seed = 42`
   checkpoints powering Phases 2 to 4 and locked `G12EC` plus all 3 `InceptionTime1D`
   seeds (`6` files total) are publicly archived with verified SHA-256 digests on Hugging
   Face (`evertonresende/ecg-shift`, revision `b15d47dffde9e799cd3120a35edd9452510780d9`).
4. **Fixed-Schedule `L5` Without Internal Validation in Locked `G12EC` (Phase 4):**
   Strict zero-leakage budget accounting ran fixed schedules for `L3`, `L4`, and `L5`
   on `G12EC` without internal early stopping or post-hoc BCTS on `L5`, contributing
   to `L5` slope overconfidence (`0.47 to 0.62`). Section 3.5 (Experiment 5A) directly
   tests budget-matched `85/15` internal ES + LR/WD grid + BCTS on `Chapman-Shaoxing`
   and `Ningbo` without touching locked `G12EC`, confirming that post-hoc BCTS rescues
   `L5` calibration while `L4 Arm S` retains discrimination parity/advantage at 191x
   fewer trainable parameters.
5. **Repo-Local Cryptographic Pre-Registration:** `configs/frozen_g12ec_lock.json` and
   `phase4_g12ec_audit_receipt_v2.json` establish tamper-evident SHA-256 verification
   within git history prior to public archival (`v1.0.0` archived on Zenodo at
   `10.5281/zenodo.25852878`, Concept DOI `10.5281/zenodo.25852877`), though the Gate 2
   lock itself was repo-local rather than registered on an external timestamped registry
   before execution.
6. **Single Source Institution and Adult Predominance:** All supervised source models
   were trained on `PTB-XL` (>99.3% adult), and excluding `1,576` flat-precordial
   pediatric `Ningbo` records improves 8-lead signal integrity while restricting
   applicability to adult 12-lead acquisitions.

---

## 6. Reproducibility, Licensing, and Reporting Compliance

All 6 hosted CC BY 4.0 source checkpoints (3 canonical Phase 2 `seed = 42` artifacts
plus all 3 `InceptionTime1D` seeds, publicly hosted on Hugging Face at
`https://huggingface.co/evertonresende/ecg-shift`, pinned revision SHA
`b15d47dffde9e799cd3120a35edd9452510780d9`) and the 4 non-archived supplementary Phase
5B multi-seed checkpoints (`XResNet1D101` and `ECG-JEPA FT` seeds `137` and `2026`,
historical SHA-256 digests, regenerable via script, non-bit-exact) are inventoried in
[docs/model_cards/source_checkpoints_model_card.md](../docs/model_cards/source_checkpoints_model_card.md).
Full TRIPOD+AI mapping: [docs/tripod_ai_checklist.md](../docs/tripod_ai_checklist.md).
Data availability, exact PhysioNet versions, and CLI reproduction commands:
[docs/data_availability_and_reproducibility.md](../docs/data_availability_and_reproducibility.md).
Citation metadata and Zenodo archival DOI (`v1.0.0`: `https://doi.org/10.5281/zenodo.25852878`;
Concept DOI: `https://doi.org/10.5281/zenodo.25852877`): [CITATION.cff](../CITATION.cff).
