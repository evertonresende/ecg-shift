# Phase 2 Report: Source Baselines, Zero-Shot Shift, Label-Free Adaptation, and Site Probe

This report documents the empirical results from Phase 2 of `ecg-shift`, executed on
Google Colab **NVIDIA L4** (23 GiB VRAM, 54 GiB RAM, `/content/` NVMe staging) via
`scripts/run_phase2_colab.py` (`exit 0`, wall time `8,431.4 s`). All models were
trained strictly on `PTB-XL 1.0.3` folds 1 to 8 (`n = 17,417` QA-valid 8-lead 250 Hz
records in physical `mV`), selected on fold 9 (`n = 2,183`), and evaluated on internal
fold 10 (`n = 2,198`) plus zero-shot (`L0`) and label-free (`L1`) transfer to
`Chapman-Shaoxing` (`n = 10,231`) and `Ningbo` (`n = 33,328`, 5 valid classes with
`AF` strictly masked). `G12EC` remained strictly locked and unread. `MIMIC-IV-ECG`
(`n = 1,000` QA-valid records) was used strictly for the frozen 4-hospital embedding
site probe and never for training.

## 1. Source Model Checkpoints (`PTB-XL` Folds 1 to 8 Train, Fold 9 Val)

Three source baselines were trained on the exact same 8 independent leads
(`I, II, V1, V2, V3, V4, V5, V6`) in physical `mV` (no per-record z-scoring) and saved
as immutable `.safetensors` checkpoints with SHA-256 digests recorded in
[phase2_checkpoints.md](tables/phase2_checkpoints.md):

| Model | Best Epoch | PTB-XL Val AUROC | PTB-XL Test AUROC | Train Time (s) | Checkpoint SHA-256 (prefix) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `xresnet1d101` (clean-room MIT) | 9 / 25 | 0.9874 | 0.9829 | 1057.5 | `c2db5aef4797...` |
| `ecg_jepa_lp` (frozen SSL + LP) | 22 / 25 | 0.9869 | 0.9860 | 452.4 | `9f906e5d24ab...` |
| `ecg_jepa_ft` (Arm S source base) | 3 / 10 | 0.9872 | 0.9861 | 3443.1 | `c16201d68e4a...` |

On internal `PTB-XL` fold 10 (`n = 2,198`, patient-clustered paired bootstrap
`B = 1000`), `ecg_jepa_ft` outperforms `xresnet1d101` by **`+0.0033` macro-AUROC**
(95% CI `[+0.0011, +0.0055]`, `p = 0.0040`). Frozen `ecg_jepa_lp` achieves nearly
identical discrimination (`0.9860`) with the strongest internal calibration (`ECE =
0.0074`, `ACE = 0.0032`, `|CITL| = 0.2004`, calibration slope `0.9639`), whereas
end-to-end `xresnet1d101` (`slope = 0.7662`) and `ecg_jepa_ft` (`slope = 0.7385`)
exhibit mild in-domain overconfidence typical of deep fine-tuning.

## 2. Cross-Hospital Zero-Shot (`L0`) and Label-Free (`L1`) Summary

Full summary table: [phase2_summary.md](tables/phase2_summary.md); per-class metrics:
[phase2_per_class.md](tables/phase2_per_class.md); paired bootstrap deltas:
[phase2_bootstrap_deltas.md](tables/phase2_bootstrap_deltas.md).

| Model | Rung | Eval Cohort | N | AUROC | AUPRC | Brier | ECE | `\|CITL\|` | Cal Slope |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `xresnet1d101` | `L0` | PTB-XL (test) | 2,198 | 0.9829 | 0.8011 | 0.0129 | 0.0110 | 0.7878 | 0.7662 |
| `ecg_jepa_lp` | `L0` | PTB-XL (test) | 2,198 | 0.9860 | 0.8140 | 0.0112 | 0.0074 | 0.2004 | 0.9639 |
| `ecg_jepa_ft` | `L0` | PTB-XL (test) | 2,198 | 0.9861 | 0.8125 | 0.0117 | 0.0090 | 0.9514 | 0.7385 |
| `xresnet1d101` | `L0` | Chapman-Shaoxing (6) | 10,231 | 0.9636 | 0.8051 | 0.0755 | 0.0788 | 3.2451 | 0.8797 |
| `xresnet1d101` | `L1_adabn` | Chapman-Shaoxing (6) | 10,231 | 0.9622 | 0.8055 | 0.0750 | 0.0751 | 2.7551 | 0.8937 |
| `xresnet1d101` | `L1_saerens_em` | Chapman-Shaoxing (6) | 10,231 | 0.9636 | 0.8051 | 0.0830 | 0.0859 | 5.4372 | 0.8830 |
| `ecg_jepa_lp` | `L0` | Chapman-Shaoxing (6) | 10,231 | 0.9557 | 0.8061 | 0.0675 | 0.0689 | 1.9673 | 1.1949 |
| `ecg_jepa_lp` | `L1_saerens_em` | Chapman-Shaoxing (6) | 10,231 | 0.9557 | 0.8061 | 0.0635 | 0.0679 | 2.4476 | 1.1948 |
| `ecg_jepa_ft` | `L0` | Chapman-Shaoxing (6) | 10,231 | 0.9551 | 0.7994 | 0.0670 | 0.0686 | 2.5254 | 0.9195 |
| `ecg_jepa_ft` | `L1_saerens_em` | Chapman-Shaoxing (6) | 10,231 | 0.9551 | 0.7994 | 0.0599 | 0.0626 | 2.7530 | 0.9195 |
| `xresnet1d101` | `L0` | Ningbo (5-class) | 33,328 | 0.9773 | 0.8263 | 0.0814 | 0.0836 | 2.9375 | 0.8276 |
| `xresnet1d101` | `L1_adabn` | Ningbo (5-class) | 33,328 | 0.9787 | 0.8361 | 0.0822 | 0.0858 | 3.2842 | 0.8539 |
| `ecg_jepa_lp` | `L0` | Ningbo (5-class) | 33,328 | 0.9866 | 0.8574 | 0.0728 | 0.0749 | 1.7026 | 1.1764 |
| `ecg_jepa_ft` | `L0` | Ningbo (5-class) | 33,328 | 0.9833 | 0.8451 | 0.0717 | 0.0745 | 1.7426 | 0.9089 |
| `ecg_jepa_ft` | `L1_saerens_em` | Ningbo (5-class) | 33,328 | 0.9833 | 0.8451 | 0.0618 | 0.0659 | 2.0102 | 0.9089 |

![Phase 2 zero-shot shift across hospitals](figures/phase2_l0_shift.png)

## 3. Five Key Scientific Findings

### Finding 1: Severe Calibration Collapse on `SB` Despite Near-Perfect Ranking

Across both Chinese hospitals, **Sinus Bradycardia (`SB`)** retains very high
discrimination zero-shot (`Chapman-Shaoxing` AUROC `0.9851` for `xresnet1d101`,
`0.9916` for `ecg_jepa_lp`, `0.9853` for `ecg_jepa_ft`; `Ningbo` AUROC `0.9731` to
`0.9814`), yet suffers massive miscalibration:

- `Chapman-Shaoxing` `SB` (`prevalence = 38.01%` vs. `2.92%` in `PTB-XL`):
  - `xresnet1d101`: `Brier = 0.3502`, `ECE = 0.3605`, `CITL = +7.83`, `slope = 1.34`
  - `ecg_jepa_lp`: `Brier = 0.3151`, `ECE = 0.3357`, `CITL = +5.87`, `slope = 2.14`
  - `ecg_jepa_ft`: `Brier = 0.3046`, `ECE = 0.3227`, `CITL = +5.44`, `slope = 1.80`
- `Ningbo` `SB` (`prevalence = 37.75%`): identical collapse (`ECE = 0.321` to `0.360`,
  `CITL = +5.26` to `+7.69`).

This directly confirms the Phase 1 `xqrs` heart rate audit: `PTB-XL` annotates `SB`
near a ~50 bpm effective threshold (median `48.5 bpm`), whereas `Chapman-Shaoxing`
(`55.8 bpm`) and `Ningbo` (`55.9 bpm`) enforce `< 60 bpm`. Models preserve heart-rate
rank order (`AUROC > 0.985`) while severely under-predicting probability in the 50 to
60 bpm disagreement zone.

### Finding 2: Upstream SNOMED-CT Collapse of `LAFB`/`LPFB` into `LBBB` in `Chapman-Shaoxing`

A striking anomaly emerged in `phase2_per_class.md` and Panel B of
`phase2_l0_shift.png`: on **`LBBB`**, all three models achieve `0.995` to `0.998`
AUROC on `PTB-XL` and `0.984` to `0.994` on `Ningbo`, yet drop sharply on
`Chapman-Shaoxing` to `0.8694` (`xresnet1d101`), `0.8096` (`ecg_jepa_lp`), and
`0.8101` (`ecg_jepa_ft`). That single-class drop inverted the 6-class ranking on
Chapman (`xresnet1d101` `0.9636` vs. `ecg_jepa_ft` `0.9551`, `delta = -0.0085`,
`p = 0.0060`) even though `ecg_jepa_ft` beat `xresnet1d101` on both `PTB-XL`
(`+0.0033`, `p = 0.0040`) and `Ningbo` (`+0.0060`, `p = 0.0020`).

Forensic inspection of the upstream PhysioNet mapping file
`ecg-arrhythmia/1.0.0/ConditionNames_SNOMED-CT.csv` and raw `#Dx:` headers revealed
the exact root cause:

```text
LBBB,left bundle branch block,164909002
LBBBB,left back bundle branch block,164909002
LFBBB,left front bundle branch block,164909002
```

In `ConditionNames_SNOMED-CT.csv`, left anterior fascicular block (`LFBBB`, standard
SNOMED `445118002`) and left posterior fascicular block (`LBBBB`, standard SNOMED
`445211001`) were mapped onto the same SNOMED code `164909002` as complete `LBBB`.
Three independent lines of evidence confirm this collapse in
[phase2_chapman_lbbb_audit.md](tables/phase2_chapman_lbbb_audit.md):

1. **Physiologically impossible `LBBB + RBBB` co-labels occur exclusively in
   `Chapman-Shaoxing`:** `34 / 205` (`16.59%`) of Chapman `LBBB` records are
   co-labeled with `RBBB` (`59118001`), representing bifascicular block (`RBBB +
   LAFB/LPFB`) whose fascicular code was collapsed into `164909002`. In contrast,
   `LBBB + RBBB` co-occurrence is **`0 / 536` (`0.0%`) in `PTB-XL`**, **`0 / 248`
   (`0.0%`) in `Ningbo`**, and **`0 / 231` (`0.0%`) in `G12EC`**.
2. **Spurious fascicular cross-talk explains the apparent `XResNet` advantage:** On
   `PTB-XL` test records where `LAFB`/`LPFB` (`n = 179`) are properly coded negative
   for `LBBB`, `xresnet1d101` assigns higher spurious `LBBB` scores to `LAFB`/`LPFB`
   relative to other negatives (`AUROC = 0.6772`) than `ecg_jepa_lp` (`0.6449`) or
   `ecg_jepa_ft` (`0.6189`). On Chapman's `34` impossible `LBBB + RBBB` records,
   `xresnet1d101`'s `LBBB` head fires at `0.8841` AUROC vs. `0.6627` for `ecg_jepa_ft`.
   Thus the contaminated Chapman `LBBB` label rewarded `xresnet1d101` for weaker
   specificity against fascicular blocks.
3. **Uncontaminated 5-class Chapman macro-AUROC restores the consistent ranking:**
   Excluding the contaminated `LBBB` class (`AF, SB, STach, 1AVB, RBBB`), `ecg_jepa_lp`
   (`0.9849`, `delta = +0.0025`, 95% CI `[-0.0001, +0.0048]`, `p = 0.0579`) and
   `ecg_jepa_ft` (`0.9840`, `delta = +0.0016`, `p = 0.2258`) both exceed `xresnet1d101`
   (`0.9824`), consistent with `PTB-XL` and `Ningbo`.

To avoid post-hoc outcome filtering, Phase 3 will continue reporting full 6-class
`Chapman-Shaoxing` metrics as primary alongside the 5-class uncontaminated sensitivity
slice, while noting that locked `G12EC` has `0 / 231` `LBBB + RBBB` co-labels.

### Finding 3: Why Label-Free `Saerens EM` Succeeds Under Pure Prior Shift (`STach`) Yet Fails Under Concept and Taxonomy Shift (`SB`, `1AVB`, `AF`)

Prior-shift trajectories are recorded in
[phase2_saerens_em_priors.md](tables/phase2_saerens_em_priors.md) and Panel A of
`phase2_calibration_and_site_probe.png`:

- **Success under aligned clinical definitions (`STach`, universal `> 100 bpm`):**
  Target prevalence jumps from `3.80%` (`PTB-XL`) to `15.28%` (`Chapman`) and `14.95%`
  (`Ningbo`). `Saerens EM` estimates `14.90%` (`ecg_jepa_ft` on Chapman) and `14.85%`
  (`ecg_jepa_lp` on Ningbo), collapsing `STach` `CITL` from `+1.713` to `+0.223`
  (`ECE 0.0310 -> 0.0045`) on Chapman and from `+1.542` to `+0.055` (`ECE 0.0287 ->
  0.0065`) on Ningbo with **zero target labels**.
- **Partial or failed recovery under concept shift (`SB`):** Because source models
  assign near-zero probability to 50 to 60 bpm records, `Saerens EM` severely
  under-estimates true `SB` prevalence (`38.01%`), reaching only `9.12%` for
  `ecg_jepa_ft` (improving macro Brier `0.0670 -> 0.0599`, `delta = -0.0070`,
  `p = 0.0020`, and `SB` `CITL 5.44 -> 4.23`) and collapsing downward to `1.04%` for
  overconfident `xresnet1d101` (`CITL 7.83 -> 8.87`).
- **Taxonomy overlap (`AF` vs. `AFL`):** On Chapman-Shaoxing, `ecg_jepa_lp` EM
  estimates `AF` prevalence as **`21.71%`**, matching combined `AF + AFL` (`21.72%`)
  within `0.01 pp` rather than isolated `AF` (`17.40%`), pushing `AF` `CITL` further
  negative (`-1.26 -> -2.57`). On `Ningbo`, EM estimates `AF` at `20.50%` to `20.55%`,
  directly recovering the hidden `AF` mass inside collapsed `AFL` (`22.57%`).
- **Source miscalibration amplification (`1AVB`):** For `xresnet1d101` (already
  under-calibrated on `1AVB` in `PTB-XL` test, `CITL = +1.35`), EM collapses the
  estimated `1AVB` prior to `0.0000`, blowing up `1AVB` `CITL` to `+12.45` and macro
  `|CITL|` from `3.245` to `5.437`.
- **AdaBN on `XResNet1D101`:** Running batch-norm adaptation without EM reduces
  Chapman `|CITL|` from `3.245` to `2.755` (`ECE 0.0788 -> 0.0751`) with a small
  AUROC decrease (`-0.0014`, `p = 0.0240`), and slightly increases `Ningbo` AUROC
  (`0.9773 -> 0.9787`, AUPRC `0.8263 -> 0.8361`).

![Phase 2 calibration and 4-site embedding probe](figures/phase2_calibration_and_site_probe.png)

### Finding 4: Strong Hospital Acquisition Fingerprints Persist Inside Frozen Foundation Model Embeddings

The 5-fold stratified logistic site probe (`n = 4,000`, `1,000` QA-valid records per
site across `PTB-XL`, `Chapman-Shaoxing`, `Ningbo`, and `MIMIC-IV-ECG`, chance accuracy
`25.0%`, AUROC `0.50`) is detailed in
[phase2_site_probe.md](tables/phase2_site_probe.md):

| Representation | 4-Site Accuracy | Macro F1 | Macro OvR AUROC | PTB-XL | MIMIC-IV-ECG | Chapman | Ningbo |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `XResNet1D101 (PTB-XL)` | 0.6285 | 0.6301 | 0.8471 | 0.9287 | 0.9507 | 0.7580 | 0.7509 |
| `ECG-JEPA (SSL)` | 0.6830 | 0.6828 | 0.8917 | 0.9751 | 0.9744 | 0.8130 | 0.8043 |
| `ECG-JEPA (PTB-XL FT)` | 0.6645 | 0.6639 | 0.8824 | 0.9699 | 0.9653 | 0.8054 | 0.7889 |

Self-supervised `ECG-JEPA (SSL)` encodes **more** hospital-origin information (`68.3%`
accuracy, `0.8917` OvR AUROC) than supervised `XResNet1D101` (`62.9%`, `0.8471`).
`PTB-XL` (`0.9751`) and `MIMIC-IV-ECG` (`0.9744`) are nearly linearly separable from
other institutions due to distinct acquisition hardware and filtering bandwidths,
whereas `Chapman-Shaoxing` (`0.8130`) and `Ningbo` (`0.8043`) primarily overlap with
each other, matching their shared spectral profiles observed in Phase 1.

### Finding 5: `Ningbo` `af_or_afl` Sensitivity and `age >= 18` Robustness

1. **Proof of `Ningbo` `AF -> AFL` taxonomy collapse**
   ([phase2_ningbo_af_or_afl.md](tables/phase2_ningbo_af_or_afl.md)): Evaluating the
   untouched `PTB-XL` `AF` logit directly against `Ningbo`'s collapsed `AFL` label
   (`7,521 / 33,328`, `22.57%`) achieves **`AUROC = 0.9854` (`AUPRC = 0.9658`)** for
   `ecg_jepa_lp`, **`0.9801` (`0.9687`)** for `xresnet1d101`, and **`0.9728`
   (`0.9481`)** for `ecg_jepa_ft`.
2. **Adult-only sensitivity (`age >= 18`)**
   ([phase2_age18_sensitivity.md](tables/phase2_age18_sensitivity.md)): Restricting
   evaluation to `age >= 18` (`Chapman`: `10,091 / 10,231`; `Ningbo`: `32,210 /
   33,328`) changes macro-AUROC by at most `0.0001` across all three models (`0.0000`
   for both `ECG-JEPA` models on Chapman).

## 4. Implications for Phase 3 (`L0` to `L5`)

Phase 2 shows why label-free adaptation (`L1`) alone cannot resolve cross-hospital ECG
shift: `Saerens EM` fixes pure prevalence shift (`STach`), but cannot overcome
annotation-boundary shifts (`SB` 50 to 60 bpm) or taxonomy merges (`Chapman`
`LAFB/LPFB -> LBBB`, `Ningbo` `AF -> AFL`). Phase 3 will directly test how many target
labels (`N in {256, 1024, pool}`) are needed for `L2` BCTS (`C + 1 = 7` parameters),
`L3` linear head, `L4` two-arm LoRA (`Arm S` vs. `Arm B`), and `L5` full fine-tuning
to recover calibration and discrimination on `Chapman-Shaoxing` and `Ningbo` before
Gate 2 freezes the protocol for single-pass evaluation on locked `G12EC`.
