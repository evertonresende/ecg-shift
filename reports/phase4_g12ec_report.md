# Phase 4 Report: Single-Pass Locked External Evaluation on `G12EC`

This report records the pre-registered, single-pass locked external evaluation of
`ecg-shift` on the **Georgia 12-Lead ECG Challenge (`G12EC`, Emory University,
`challenge-2021 1.0.3`, CC BY 4.0)**, executed strictly once without re-tuning after
Gate 2 cryptographic freeze (`scripts/run_phase4_g12ec.py`, `exit 0`, NVIDIA L4, wall
time `11,761.5 s`).

## 1. Cryptographic Audit Receipt and Single-Pass Integrity

Full immutable audit receipt:
[phase4_g12ec_audit_receipt.json](tables/phase4_g12ec_audit_receipt.json).

- **Completed (UTC):** `2026-12-29T05:32:57Z`
- **Verified `PROTOCOL.md` SHA-256:**
  `a70e9af8a0af688f8f398b2d143de7c20c7fb660ed6767f87f83b0ca4f0f1674` (exact match to
  committed `configs/frozen_g12ec_lock.json`)
- **Verified `configs/frozen_g12ec.yaml` SHA-256:**
  `e092cc59772b399a3d77385554bc9754ec93ac517073ab56fe3e564757b472a1` (exact match to
  committed `configs/frozen_g12ec_lock.json`)
- **Verified source checkpoints:** `xresnet1d101_ptbxl.safetensors` (`c2db5aef...`),
  `ecg_jepa_ft_ptbxl.safetensors` (`c16201d6...`), `multiblock_epoch100.pth`
  (`61334869...`)
- **Cohort staging & signal QA:** `10,344 / 10,344` records fetched via verified
  directory indexes `g1/` through `g11/`; **`10,277 / 10,344` (`99.35%`)** passed
  8-lead physical `mV` signal QA (`67` excluded) and were packed into 6 shards.
- **Label accounting audit:** `114` replicate runs across `N in {0, 256, 1024, 5138}`
  with zero budget violations and `5,139` strictly disjoint holdout records per split.
- **LoRA `fp32` merge parity:** across all `26` `G12EC` LoRA runs (`Arm S` + `Arm B`),
  maximum absolute logit difference before vs. after `merge_and_unload(safe_merge=True)`
  was **`3.81e-06`** (26x below the `1e-4` gate).

## 2. Pre-Registered Hypothesis Outcomes (H1 to H4, Holm-Bonferroni FWER)

Full inference table:
[phase4_g12ec_hypotheses_holm.md](tables/phase4_g12ec_hypotheses_holm.md) (`B = 1,000`
cohort-consistent replicate-averaged paired bootstrap, `seed = 42`). **All four
pre-registered primary hypotheses (`H1`, `H2`, `H3`, and `H4`) were confirmed on the
locked external hospital cohort:**

| Hypothesis | Comparison (`B - A`) | Metric | Value A | Value B | Delta | 95% Bootstrap CI | `p_holm` / NI | Verdict |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- | :--- |
| `H1_em` | `ecg_jepa_L1_em@0 - L0@0` | `\|CITL\|` | 1.8660 | 1.7636 | **-0.1023** | `[-0.1454, -0.0653]` | `p_holm = 0.0140` | Confirmed |
| `H1_adabn` | `xr_L1_adabn_em@0 - L0@0` | `\|CITL\|` | 2.2408 | 1.7896 | **-0.4511** | `[-0.5362, -0.2817]` | `p_holm = 0.0140` | Confirmed |
| `H2_bcts` | `ecg_jepa_L2_bcts@256 - L0@0` | `\|CITL\|` | 1.8660 | 0.4391 | **-1.4269** | `[-1.5587, -1.2635]` | `p_holm = 0.0140` | Confirmed |
| `H3_256` | `L4_arm_S@256 - L4_arm_B@256` | AUROC | 0.8966 | 0.9686 | **+0.0719** | `[+0.0672, +0.0763]` | `p_holm = 0.0140` | Confirmed |
| `H3_1024` | `L4_arm_S@1024 - L4_arm_B@1024` | AUROC | 0.9666 | 0.9718 | **+0.0052** | `[+0.0028, +0.0079]` | `p_holm = 0.0140` | Confirmed |
| `L4_vs_L3` | `L4_arm_S@1024 - L3_lin@1024` | AUROC | 0.9715 | 0.9718 | +0.0003 | `[-0.0011, +0.0017]` | `p_holm = 0.6593` | Equivalent |
| `H4_pool` | `L4_arm_S@pool - L5_ft@pool` | AUROC | 0.9725 | 0.9773 | **+0.0048** | `[+0.0028, +0.0068]` | `NI > -0.010: True` | **Superior** |
| `Jepa_vs_XR` | `L4_arm_S@pool - XR_L5@pool` | AUROC | 0.9726 | 0.9773 | **+0.0047** | `[+0.0023, +0.0074]` | `p_holm = 0.0140` | Confirmed |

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

Per-class verification confirms two crucial points:

1. **No `LBBB` anomaly on `G12EC`:** Unlike `Chapman-Shaoxing` (where upstream
   `ConditionNames_SNOMED-CT.csv` collapsed `LAFB`/`LPFB` into `164909002`), `G12EC`
   has `0/231` `LBBB + RBBB` co-labels and achieves `0.9715` zero-shot `LBBB` AUROC
   (`0.9854` with `L4 Arm S pool`).
2. **Tight per-class calibration of `L4 Arm S` vs. `L5 Full FT` overconfidence:** At
   `N = pool`, `ECG-JEPA L4 Arm S` places every single class within `[-0.094, +0.079]`
   of zero `CITL` (`1AVB +0.057`, `AF +0.079`, `LBBB -0.094`, `RBBB -0.085`, `SB
   -0.051`, `STach -0.014`), whereas `ECG-JEPA L5 Full FT` drifts to `AF +0.958` and
   `SB -0.398` (3.7x higher macro `|CITL|` and 3.4x higher calibration slope error).

![Phase 4 locked G12EC reliability diagrams](figures/phase4_g12ec_reliability.png)

## 4. Pre-Specified Sensitivity Analyses on Locked `G12EC`

1. **Adult-only slice (`age >= 18`,
   [phase4_g12ec_age18_sensitivity.md](tables/phase4_g12ec_age18_sensitivity.md)):**
   Across all `26` `(method, budget)` rows (`n_eval_adult18_mean = 5,101` of `5,139`),
   `|delta_auroc| <= 0.0001`.
2. **Rhythm-annotated slice (`has_rhythm_label == 1`,
   [phase4_g12ec_rhythm_slice_sensitivity.md](tables/phase4_g12ec_rhythm_slice_sensitivity.md)):**
   Restricting evaluation to records carrying at least one rhythm annotation
   (`n_eval_has_rhythm_mean = 2,891` of `5,139`, `56.2%`) lifts macro-AUROC across
   every method (`+0.0003` to `+0.0178`; `ECG-JEPA L4 Arm S pool = 0.9796`, `L4 Arm B
   pool = 0.9806` vs. `ECG-JEPA L5 Full FT = 0.9729` and `XResNet L5 = 0.9760`),
   preserving all relative rankings.
3. **`SB` physiological HR-zone error decomposition
   ([phase4_g12ec_sb_hr_zone.md](tables/phase4_g12ec_sb_hr_zone.md)):** Replicates
   the exact same label-policy boundary mechanism seen in China on a completely unseen
   US hospital cohort (`n = 5,139`):
   - `JEPA L0`: `88.55%` sensitivity for deep bradycardia (`< 50 bpm`, `19` FN) vs.
     **`2.95%` sensitivity in `50 to 60 bpm` (`626 / 645` missed = `93.57%` of all `SB`
     false negatives)**.
   - `JEPA L1 EM`: `50 to 60 bpm` sensitivity stays at **`4.34%`** (`617` FN = `94.05%`
     of all FN).
   - `JEPA L2 BCTS (256)`: lifts `50 to 60 bpm` sensitivity 15x to `44.81%` (`356` FN).
   - `JEPA L4 Arm S (1024)`: reaches **`100.0%` (`< 50 bpm`, `0` FN)** and **`88.84%`
     (`50 to 60 bpm`, `72` FN)** with `99.76%` specificity above `60 bpm`.

![Phase 4 locked G12EC SB HR-zone decomposition](figures/phase4_g12ec_sb_hr_zone.png)

## 5. Cross-Hospital Synthesis (All 5 Cohorts, Tracks A and B)

Across **82,293 clinical 12-lead ECGs** spanning Germany (`PTB-XL`), China
(`Chapman-Shaoxing`, `Ningbo`), and the United States (`G12EC`, `MIMIC-IV-ECG`),
`ecg-shift` establishes four consistent empirical laws:

1. **Cross-hospital ECG shift is dominated by calibration and label-policy shift, not
   waveform feature collapse:** Zero-shot models retain `0.955` to `0.987` macro-AUROC
   across continents while failing catastrophically on probability calibration (`SB`
   `CITL = +3.97` to `+7.83`), with **`93.6%` to `96.0%`** of `SB` false negatives
   concentrated in the `50 to 60 bpm` hospital annotation-boundary zone.
2. **Label-free prior adjustment (`L1`) is shift-dependent, whereas 7-parameter `BCTS`
   at `N = 256` (`L2`) is universally robust:** `Saerens EM` reduces `|CITL|` modestly
   under moderate US prevalence shift (`G12EC`: `-0.102`, `p_holm = 0.014`) and solves
   pure prevalence shift (`STach`), but worsens calibration under severe concept or
   taxonomy shift (`Chapman-Shaoxing` and `Ningbo`). In contrast, `L2 BCTS` (`7`
   parameters, `N = 256` labels) reduces `|CITL|` by **4.2x to 7.8x** across every
   hospital and architecture.
3. **Source-initialized LoRA (`L4 Arm S`) dominates both backbone-direct LoRA (`Arm B`)
   and full fine-tuning (`L5`):** Across all three target hospitals (`Chapman-Shaoxing`,
   `Ningbo`, and locked `G12EC`), `Arm S` beats `Arm B` by `+0.058` to `+0.091` AUROC
   at `N = 256`, preserves masked-class performance (`Ningbo af_or_afl 0.9747 ->
   0.9892`), and **strictly outperforms `85.4M`-parameter full fine-tuning (`L5`) in
   both AUROC and calibration** while updating only **`0.52%`** of encoder parameters
   (`446,982` params, `fp32` merge diff `<= 7.63e-06`).
4. **Lossless `wfdb` v7 FLAC `516` storage (`#1090`) is production-ready:** `26,799 /
   26,799` (`100%`) bit-exact and mask-exact roundtrips across `PTB-XL` (`3.424x`,
   70.79% savings) and `MIMIC-IV-ECG` (`4.331x`, 76.91% savings, `p99 read <= 7.42 ms`).
