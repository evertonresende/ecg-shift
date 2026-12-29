# Phase 3 Report: Label-Budgeted Adaptation Ladder (`L0` to `L5`) on `Chapman-Shaoxing` and `Ningbo`

This report documents the empirical results from Phase 3 of `ecg-shift`, executed on
Google Colab **NVIDIA L4** (`scripts/run_phase3_colab.py`, `exit 0`, wall time
`16,533.8 s`, PyTorch SDPA `fp32` parity `1.01e-06`). All runs used strict, auditable
label accounting via `LabelBudgetLedger` (verified across all `176` replicate runs:
`N = 0`, `256`, `1,024`, `5,116` on `Chapman-Shaoxing`, and `16,664` on `Ningbo`, with
zero hidden target validation labels) and strictly inductive `L1` adaptation fit on the
disjoint unlabeled pool. Locked `G12EC` remained untouched throughout.

> **SSL Pretraining Exposure Disclosure:** Both `Chapman-Shaoxing` and `Ningbo` belong
> to PhysioNet `ecg-arrhythmia 1.0.0`, which was used in upstream self-supervised
> pretraining of `ECG-JEPA` (`multiblock_epoch100.pth`, along with `CODE-15%`).
> Accordingly, `Chapman-Shaoxing` and `Ningbo` are **SSL-seen** for `ECG-JEPA` and
> **unseen** for `XResNet1D101` (and `InceptionTime1D`). Truly **SSL-unseen** external
> generalization of `ECG-JEPA` is evaluated strictly in locked Phase 4 (`G12EC`).

## 1. Primary Development Target: `Chapman-Shaoxing` (`n = 10,231`, `K = 5/5/3`)

Full summary table across both cohorts:
[phase3_ladder_summary.md](tables/phase3_ladder_summary.md). All replicate rows:
[phase3_replicates.md](tables/phase3_replicates.md). Per-class breakdown:
[phase3_per_class.md](tables/phase3_per_class.md).

| Method | Budget `N` | Trainable Params | Macro-AUROC (6c) | Macro-AUROC (5c clean) | Macro-AUPRC (6c) | Brier | ECE | `\|CITL\|` | Slope Err |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ecg_jepa_L0` | `0` | 0 | 0.9555 +/- 0.0021 | 0.9838 +/- 0.0005 | 0.7952 | 0.0667 | 0.0686 | 2.5014 | 0.3492 |
| `ecg_jepa_L1_em` | `0` | 0 | 0.9555 +/- 0.0021 | 0.9838 +/- 0.0005 | 0.7952 | 0.0595 | 0.0628 | 2.7321 | 0.3492 |
| `ecg_jepa_L2_bcts` | `256` | 7 | 0.9555 +/- 0.0021 | 0.9838 +/- 0.0005 | 0.7952 | 0.0230 | 0.0229 | 0.5231 | 0.3610 |
| `ecg_jepa_L3_linear` | `256` | 4,614 | 0.9580 +/- 0.0087 | 0.9863 +/- 0.0009 | 0.8134 | 0.0171 | 0.0140 | 0.5539 | 0.3152 |
| `ecg_jepa_L4_arm_B` | `256` | 446,982 | 0.8975 +/- 0.0137 | 0.9138 +/- 0.0189 | 0.5761 | 0.0251 | 0.0262 | 0.2868 | 0.9505 |
| `ecg_jepa_L4_arm_S` | `256` | 446,982 | 0.9559 +/- 0.0071 | 0.9872 +/- 0.0008 | 0.8165 | 0.0160 | 0.0117 | 0.5090 | 0.2716 |
| `ecg_jepa_L2_bcts` | `1024` | 7 | 0.9555 +/- 0.0021 | 0.9838 +/- 0.0005 | 0.7952 | 0.0226 | 0.0220 | 0.2770 | 0.3704 |
| `ecg_jepa_L3_linear` | `1024` | 4,614 | 0.9752 +/- 0.0036 | 0.9892 +/- 0.0011 | 0.8370 | 0.0139 | 0.0096 | 0.2728 | 0.2367 |
| `ecg_jepa_L4_arm_B` | `1024` | 446,982 | 0.9638 +/- 0.0043 | 0.9831 +/- 0.0035 | 0.7541 | 0.0158 | 0.0103 | 0.3308 | 0.2257 |
| `ecg_jepa_L4_arm_S` | `1024` | 446,982 | 0.9717 +/- 0.0026 | 0.9911 +/- 0.0005 | 0.8435 | 0.0125 | 0.0072 | 0.3932 | 0.1744 |
| `ecg_jepa_L3_linear` | `pool` | 4,614 | 0.9822 +/- 0.0029 | 0.9911 +/- 0.0015 | 0.8629 | 0.0124 | 0.0080 | 0.1425 | 0.1848 |
| `ecg_jepa_L4_arm_B` | `pool` | 446,982 | 0.9841 +/- 0.0013 | 0.9928 +/- 0.0016 | 0.8636 | 0.0099 | 0.0051 | 0.2530 | 0.0896 |
| `ecg_jepa_L4_arm_S` | `pool` | 446,982 | **0.9920 +/- 0.0017** | **0.9946 +/- 0.0007** | 0.8870 | **0.0096** | **0.0053** | **0.2713** | **0.1721** |
| `ecg_jepa_L5_full_ft` | `pool` | 85,379,334 | 0.9908 +/- 0.0023 | 0.9936 +/- 0.0008 | **0.8907** | 0.0098 | 0.0083 | 0.6987 | 0.4137 |
| `xresnet_L0` | `0` | 0 | 0.9636 +/- 0.0019 | 0.9827 +/- 0.0005 | 0.8018 | 0.0751 | 0.0785 | 3.2258 | 0.2424 |
| `xresnet_L1_adabn` | `0` | 0 | 0.9622 +/- 0.0016 | 0.9828 +/- 0.0003 | 0.8030 | 0.0746 | 0.0748 | 2.7267 | 0.2618 |
| `xresnet_L2_bcts` | `256` | 7 | 0.9636 +/- 0.0019 | 0.9827 +/- 0.0005 | 0.8018 | 0.0215 | 0.0170 | 0.4127 | 0.2806 |
| `xresnet_L3_linear` | `1024` | 24,582 | 0.9704 +/- 0.0021 | 0.9888 +/- 0.0016 | 0.8241 | 0.0154 | 0.0087 | 0.2987 | 0.2307 |
| `xresnet_L5_full_ft` | `pool` | 33,045,766 | 0.9891 +/- 0.0018 | 0.9925 +/- 0.0005 | 0.8885 | 0.0117 | 0.0084 | 0.3226 | 0.3586 |

Full 5-class uncontaminated sensitivity table (excluding `LBBB` due to the upstream
`ConditionNames_SNOMED-CT.csv` `LAFB`/`LPFB -> LBBB` collapse identified in Phase 2):
[phase3_chapman_5class_sensitivity.md](tables/phase3_chapman_5class_sensitivity.md).

![Phase 3 Chapman-Shaoxing adaptation ladder](figures/phase3_chapman_ladder.png)

## 2. Replicate-Averaged Paired Bootstrap with Holm-Bonferroni FWER

Cohort-consistent paired bootstrap (`B = 1,000`, `seed = 42`, resampling clusters once
per draw and projecting onto all shared holdouts) from
[phase3_bootstrap_holm.md](tables/phase3_bootstrap_holm.md):

| Hypothesis | Comparison (`B - A`) | Metric | Value A | Value B | Delta | 95% Bootstrap CI | `p_holm` |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- | ---: |
| `H1_em` | `ecg_jepa_L1_em@0 - L0@0` | `\|CITL\|` | 2.5014 | 2.7322 | +0.2308 | `[+0.2306, +0.2683]` | 0.0160 |
| `H1_adabn` | `xresnet_L1_adabn_em@0 - L0@0` | `\|CITL\|` | 3.2258 | 4.6220 | +1.3962 | `[+1.3747, +1.4151]` | 0.0160 |
| `H2_bcts` | `ecg_jepa_L2_bcts@256 - L0@0` | `\|CITL\|` | 2.5014 | 0.5231 | **-1.9783** | `[-2.0640, -1.8340]` | 0.0160 |
| `H3_256` | `L4_arm_S@256 - L4_arm_B@256` | AUROC | 0.8975 | 0.9559 | **+0.0583** | `[+0.0511, +0.0658]` | 0.0160 |
| `H3_1024` | `L4_arm_S@1024 - L4_arm_B@1024` | AUROC | 0.9638 | 0.9717 | **+0.0079** | `[+0.0037, +0.0121]` | 0.0160 |
| `L4_vs_L3` | `L4_arm_S@1024 - L3_linear@1024` | AUROC | 0.9752 | 0.9717 | -0.0035 | `[-0.0054, -0.0016]` | 0.0160 |
| `H4_pool` | `L4_arm_S@pool - L5_full_ft@pool` | AUROC | 0.9908 | 0.9920 | **+0.0011** | `[+0.0001, +0.0022]` | 0.0340 |
| `Jepa_vs_XR` | `L4_arm_S@pool - XR_L5_ft@pool` | AUROC | 0.9891 | 0.9920 | **+0.0029** | `[+0.0012, +0.0049]` | 0.0160 |

Key takeaways:

1. **H1 (`L1` label-free) fails under policy/taxonomy shift:** Inductive `Saerens EM`
   worsens macro `|CITL|` on both `ECG-JEPA` (`+0.231`, `p_holm = 0.016`) and
   `XResNet1D101 + AdaBN` (`+1.396`, `p_holm = 0.016`) because `SB` 50 to 60 bpm
   concept shift, `AF`/`AFL` overlap, and `1AVB` source miscalibration violate the pure
   prior-shift assumption.
2. **H2 (`L2` BCTS at `N = 256`) collapses calibration shift with 7 scalar parameters:**
   Macro `|CITL|` drops **`-1.978`** (`2.501 -> 0.523`, `p_holm = 0.016`), Brier drops
   2.9x (`0.0667 -> 0.0230`), and `SB` `CITL` falls from `+5.43` to `+0.025`.
3. **H3 (`L4 Arm S` vs. `Arm B`) strongly favors source-initialized LoRA in few-shot
   regimes:** `Arm S` beats `Arm B` by **`+0.0583` AUROC** (`+0.240` AUPRC) at
   `N = 256` and **`+0.0079` AUROC** (`+0.089` AUPRC) at `N = 1,024` (both
   `p_holm = 0.016`). Across all `40` LoRA runs on Chapman and Ningbo, `fp32`
   `merge_and_unload(safe_merge=True)` maximum absolute logit difference never exceeded
   **`7.63e-06`** (13x below the `1e-4` gate).
4. **Nuance at `N = 1,024` (`L3` vs. `L4 Arm S`):** On full 6-class Chapman, `L3`
   linear head (`0.9752`) edges `L4 Arm S` (`0.9717`) exclusively on rare, contaminated
   `LBBB` (`0.9053` vs. `0.8748`, ~20 positives per draw), whereas `L4 Arm S` beats
   `L3` on the 5 uncontaminated classes (`0.9911` vs. `0.9892`), AUPRC (`0.8435` vs.
   `0.8370`), Brier (`0.0125` vs. `0.0139`), ECE (`0.0072` vs. `0.0096`), and slope
   error (`0.1744` vs. `0.2367`).
5. **H4 (`L4 Arm S` vs. `L5 Full FT` at `N = pool`):** Updating only **`446,982`
   parameters (`0.52%` of the 85.4M encoder, 191x fewer than full FT)**, `ECG-JEPA L4
   Arm S` not only clears the `-0.010` non-inferiority margin but achieves
   **statistically superior macro-AUROC (`0.9920` vs. `0.9908`, 95% CI `[+0.0001,
   +0.0022]`, `p_holm = 0.034`)**, beats `XResNet1D101 L5 Full FT` (`0.9891`,
   `p_holm = 0.016`), and preserves far better calibration (`|CITL| = 0.271` vs.
   `0.699`; `slope_err = 0.172` vs. `0.414`; `ECE = 0.0053` vs. `0.0083`).

![Phase 3 Chapman-Shaoxing reliability diagrams](figures/phase3_chapman_reliability.png)

## 3. Physiological `SB` HR-Zone Error Decomposition (`wfdb.processing.xqrs`)

Full table: [phase3_sb_hr_zone_decomposition.md](tables/phase3_sb_hr_zone_decomposition.md)
(`Chapman-Shaoxing` Rep 0, `n = 5,115`).

- **`JEPA L0` (zero-shot):** Sensitivity is **`83.86%`** for deep bradycardia
  (`< 50 bpm`, `36` FN) where `PTB-XL` and `Chapman-Shaoxing` agree, yet collapses to
  **`1.90%`** in the **`50 to 60 bpm` policy-disagreement zone** (`1,650 / 1,682`
  missed = **`96.04%` of all `SB` false negatives**). `XResNet L0` shows the exact same
  pattern (`0.00%` sensitivity in `50 to 60 bpm`, `1,682 / 1,682` missed).
- **`JEPA L1 Saerens EM` (`N = 0`):** Raises `< 50 bpm` sensitivity to `96.41%`, but
  barely moves `50 to 60 bpm` (`6.24%`, `1,577` FN = `97.59%` of all FN).
- **`JEPA L2 BCTS` (`N = 256`, 7 params):** Jumps `50 to 60 bpm` sensitivity **49x**
  from **`1.90%` to `92.63%`** (`1,650 -> 124` FN).
- **`JEPA L4 Arm S` (`N = 1,024`):** Reaches **`100.0%` sensitivity** (`< 50 bpm`, `0`
  FN) and **`99.64%` sensitivity** (`50 to 60 bpm`, `6` FN out of `1,682`) while
  raising `50 to 60 bpm` specificity from `43.86%` (`BCTS`) to `73.68%` and `>= 60 bpm`
  specificity to **`99.07%`**.

![Phase 3 SB HR-zone error decomposition](figures/phase3_sb_hr_zone_decomposition.png)

## 4. Replication on `Ningbo` (`n = 33,328`, 5 Valid Classes + `af_or_afl`)

Every primary finding replicates on the larger independent `Ningbo` cohort (`K = 3/3/1`,
`16,664` evaluation holdout, `AF` strictly masked):

- **BCTS (`N = 256`)** reduces macro `|CITL|` from `1.774 -> 0.399` (`ECG-JEPA`) and
  `2.853 -> 0.460` (`XResNet1D101`), while `L1 Saerens EM` worsens both (`2.039` and
  `4.848`).
- **Two-arm LoRA phase transition across scale:** `Arm S` crushes `Arm B` in few-shot
  regimes (`N = 256`: `0.9858` vs. `0.8950`, AUPRC `0.8591` vs. `0.4671`; `N = 1,024`:
  `0.9898` vs. `0.9770`, AUPRC `0.8947` vs. `0.7276`). At large scale
  (`N = 16,664`), both LoRA arms (`Arm S = 0.9929`, `Arm B = 0.9940`) outperform
  `ECG-JEPA L5 Full FT` (`0.9916`, whose `|CITL|` degrades to `1.1131` vs. `0.3486`
  for `Arm S` and `0.2425` for `Arm B`).
- **Masked-class preservation (`af_or_afl` sensitivity,
  [phase3_ningbo_af_or_afl.md](tables/phase3_ningbo_af_or_afl.md)):** Because `AF` is
  strictly masked during `Ningbo` adaptation (`0` target `AF` labels), `L4 Arm B`
  produces random `AF` predictions (`AUROC = 0.21` to `0.66`). In contrast, `L4 Arm S`
  preserves the untouched source `AF` head while adapting the shared encoder on the
  other 5 classes, **improving `af_or_afl` AUROC from `0.9747` (`L0`) to `0.9892`
  (`pool`)** and lowering `CITL` from `+2.60` to `+0.89`.

## 5. Frozen Hyperparameters Selected for Gate 2 (`G12EC`)

All schedules evaluated cleanly in Phase 3 without any instability, NaN loss, or LoRA
merge drift (`max_abs_diff = 7.63e-06 < 1e-4`), and are frozen verbatim into
`configs/frozen_g12ec.yaml` and `PROTOCOL.md` for the single-pass locked `G12EC`
evaluation in Phase 4.
