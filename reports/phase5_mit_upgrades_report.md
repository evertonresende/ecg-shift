# Phase 5 Supplementary Report: Fair `L5` Ablation, Multi-Seed 3-Architecture Generalization, and Track B Multi-Codec Reference

This report documents the post-lock supplementary GPU experiments executed on
development cohorts (`PTB-XL`, `Chapman-Shaoxing`, and `Ningbo`) via
[scripts/run_phase5_gpu_mit_upgrades.py](../scripts/run_phase5_gpu_mit_upgrades.py)
on an NVIDIA L4 (`PyTorch 2.16.0+cu132`, `wfdb 7.0.0`, `peft 0.22.0`). Locked
`G12EC` was **never downloaded, loaded, tuned, or re-evaluated** during Phase 5,
preserving the Gate 2 single-pass integrity intact.

> The complementary Track B storage experiment (Experiment 5C: 2,000-record multi-codec
> and `POSIX_FADV_DONTNEED` cold-cache benchmark across `wfdb 16`, `212`, `gzip-6`,
> `zstd-3`, `wfdb 516`, and FLAC levels `0.0/0.5/1.0`) is documented independently in
> [track_b_wfdb_flac_report.md](track_b_wfdb_flac_report.md) and
> [docs/wfdb_pr1090_benchmark_comment.md](../docs/wfdb_pr1090_benchmark_comment.md).

---

## 1. Experiment 5A: Strictly Budget-Accounted Fair `L5 Full FT` (`85/15` Internal Early Stopping + LR/WD Sweep + `BCTS`) vs. `L4 Arm S` and `L3`

In Phases 3 and 4, strict zero-leakage label accounting ran fixed schedules for `L3`,
`L4`, and `L5` without internal target early stopping or post-hoc recalibration on `L5`,
raising a fair methodological question: *does `L5` full fine-tuning lose calibration
and parity against `L4` LoRA purely because it lacks early stopping, hyperparameter
selection, and post-hoc `BCTS`?*

To test this directly without breaking budget parity, Experiment 5A partitions each
target adaptation pool (`N = pool`, `5,116` on `Chapman-Shaoxing` `K = 3`, `16,664` on
`Ningbo` `K = 1`) internally into `85%` training / `15%` validation strictly inside the
same `LabelBudgetLedger` (`n_labels_spent == pool_n`, zero leakage from held-out
`eval_ids`), sweeps a 3-configuration LR/weight-decay grid (12 to 20 epochs) with early
stopping on the internal `15%` validation slice, and fits 7-parameter post-hoc `BCTS`
on that same `15%` internal validation slice (note: reusing the ES validation split for
`BCTS` keeps total spent labels strictly equal to `pool_n`; `L5` intentionally receives
a larger hyperparameter search budget of 3 configs x 12 to 20 epochs vs. 1 config x 10
epochs for `L4` so any remaining `L4` parity is conservative against `L5`).

![Budget-Matched Fair L5 Full FT Ablation on Chapman-Shaoxing](figures/phase5a_fair_l5_ablation.png)

### Summary Metrics (`N = pool`, Exact Same Label Budget Across All Methods)

Full tables: [phase5a_fair_l5_summary.md](tables/phase5a_fair_l5_summary.md),
[phase5a_fair_l5_replicates.md](tables/phase5a_fair_l5_replicates.md), and paired
Holm-Bonferroni bootstrap in [phase5a_fair_l5_bootstrap.md](tables/phase5a_fair_l5_bootstrap.md).
Note: Experiment 5A averages across `K = 3` adaptation draws (`seed = 42`) on
`Chapman-Shaoxing` and a single `K = 1` draw on `Ningbo` (point estimate without
replicate SD), whereas Experiment 5B below averages across `S = 3` independent source
seeds (`42, 137, 2026`, `rep = 0`), explaining minor point-estimate differences such as
`Chapman` `L3 |CITL|` (`0.1472` in 5A vs. `0.1983` in 5B).

| Cohort | Method | Trainable Params | Macro-AUROC (Mean +/- SD) | Macro-AUPRC | Brier | ECE | Macro `\|CITL\|` | Macro `\|Slope - 1\|` |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `Chapman-Shaoxing` (`K=3`) | `ecg_jepa_L3_linear` | 4,614 | 0.9863 +/- 0.0022 | 0.8688 | 0.0114 | 0.0068 | **0.1472** | 0.1674 |
| `Chapman-Shaoxing` (`K=3`) | `ecg_jepa_L4_arm_S_fixed` | 446,982 | **0.9918 +/- 0.0014** | 0.8869 | **0.0096** | 0.0056 | 0.2314 | 0.1702 |
| `Chapman-Shaoxing` (`K=3`) | `ecg_jepa_L4_arm_S_es_bcts` | 446,982 | 0.9914 +/- 0.0018 | 0.8833 | 0.0098 | **0.0052** | 0.2890 | **0.0782** |
| `Chapman-Shaoxing` (`K=3`) | `ecg_jepa_L5_fixed_8ep` | 85,379,334 | 0.9909 +/- 0.0020 | **0.8916** | 0.0099 | 0.0083 | 0.6821 | 0.4149 |
| `Chapman-Shaoxing` (`K=3`) | `ecg_jepa_L5_fair_es` (raw) | 85,379,334 | 0.9905 +/- 0.0025 | 0.8875 | 0.0101 | 0.0086 | 0.8140 | 0.4316 |
| `Chapman-Shaoxing` (`K=3`) | `ecg_jepa_L5_fair_es_bcts` | 85,379,334 | 0.9905 +/- 0.0025 | 0.8875 | 0.0098 | 0.0060 | 0.3205 | 0.1366 |
| `Chapman-Shaoxing` (`K=3`) | `xresnet_L5_fair_es` (raw) | 33,045,766 | 0.9884 +/- 0.0019 | 0.8817 | 0.0121 | 0.0087 | 0.5237 | 0.2592 |
| `Chapman-Shaoxing` (`K=3`) | `xresnet_L5_fair_es_bcts` | 33,045,766 | 0.9884 +/- 0.0019 | 0.8817 | 0.0118 | 0.0070 | 0.3313 | 0.1816 |
| `Ningbo` (`K=1`) | `ecg_jepa_L3_linear` | 4,614 | 0.9922 | 0.9090 | 0.0085 | 0.0049 | 0.2895 | 0.1620 |
| `Ningbo` (`K=1`) | `ecg_jepa_L4_arm_S_fixed` | 446,982 | 0.9937 | 0.9250 | 0.0067 | 0.0042 | 0.3841 | 0.2935 |
| `Ningbo` (`K=1`) | `ecg_jepa_L4_arm_S_es_bcts` | 446,982 | 0.9941 | 0.9219 | 0.0067 | 0.0027 | 0.2916 | 0.0754 |
| `Ningbo` (`K=1`) | `ecg_jepa_L5_fixed_8ep` | 85,379,334 | 0.9920 | 0.9247 | 0.0069 | 0.0059 | 0.9636 | 0.4879 |
| `Ningbo` (`K=1`) | `ecg_jepa_L5_fair_es` (raw) | 85,379,334 | 0.9921 | 0.9261 | 0.0073 | 0.0060 | 1.0582 | 0.2550 |
| `Ningbo` (`K=1`) | `ecg_jepa_L5_fair_es_bcts` | 85,379,334 | 0.9921 | **0.9261** | **0.0064** | **0.0025** | 0.3212 | **0.0714** |
| `Ningbo` (`K=1`) | `xresnet_L5_fair_es` (raw) | 33,045,766 | **0.9942** | 0.9210 | 0.0078 | 0.0048 | 0.4582 | 0.3278 |
| `Ningbo` (`K=1`) | `xresnet_L5_fair_es_bcts` | 33,045,766 | **0.9942** | 0.9210 | 0.0075 | 0.0027 | **0.1964** | 0.0835 |

### Key Conclusions from Experiment 5A

1. **Post-hoc `BCTS` (not early stopping + LR/WD sweep alone) rescues `L5` calibration:**
   On both cohorts, `85/15` early stopping + LR/WD grid *without* `BCTS` (`L5_fair_es`
   raw) actually worsens `|CITL|` relative to fixed-schedule `L5_fixed_8ep` (`0.6821 ->
   0.8140` on `Chapman-Shaoxing`; `0.9636 -> 1.0582` on `Ningbo`). Pairing that regime
   with 7-parameter post-hoc `BCTS` (`L5_fair_es_bcts`; `T = 1.53 to 1.80` on `Chapman`,
   `1.30` on `Ningbo`) drives the entire calibration rescue: relative to the
   bootstrapped `L5_fixed_8ep` baseline, `L5_fair_es_bcts` slashes `|CITL|` significantly
   on both cohorts (`-0.3616`, 95% CI `[-0.5739, -0.1985]`, `p_holm = 0.012` on
   `Chapman`; `-0.6425`, CI `[-0.9427, -0.4294]`, `p_holm = 0.012` on `Ningbo`) and
   cuts slope error 3.0x to 6.8x (`0.4149 -> 0.1366` and `0.4879 -> 0.0714`). Within the
   fair ES arm itself (`L5_fair_es` raw -> `L5_fair_es_bcts`), the descriptive
   (unbootstrapped) `BCTS` reduction is even larger (`|CITL|` `-0.4935` on `Chapman` and
   `-0.7370` on `Ningbo`; slope error down 3.16x `0.4316 -> 0.1366` and 3.57x `0.2550 ->
   0.0714`).
2. **Even against this generously tuned `L5 + BCTS`, 191x-smaller `L4 Arm S` maintains AUROC parity and superior slope calibration:**
   On `Chapman-Shaoxing`, `ecg_jepa_L4_arm_S_fixed` (`0.9918`) matches/slightly leads
   `L5_fair_es_bcts` (`0.9905`; `delta = +0.0013`, unadjusted 95% CI `[+0.0002,
   +0.0025]`, `p_raw = 0.026`, **non-significant after Holm correction `p_holm =
   0.104`**), while `L4_arm_S_es_bcts` achieves `0.9914` AUROC (`delta = +0.0008`, CI
   `[-0.0003, +0.0019]`, `p_raw = 0.162`, `p_holm = 0.486`), lower `|CITL|` (`0.2890`
   vs. `0.3205`, `p_holm = 0.486`), and the lowest slope error (`0.0782` vs. `0.1366`),
   with IEEE-754 `fp32` merge parity `<= 7.63e-06`. On `Ningbo` (`K = 1` single draw, no
   replicate SD), `L4_arm_S_es_bcts` reaches `0.9941` vs. `L5_fair_es_bcts` `0.9921`
   (`delta = +0.0020`, CI `[-0.0005, +0.0056]`, `p_raw = 0.150`, `p_holm = 0.749`).
3. **Clarifying when `L4` beats frozen `L3` vs. when `L3` suffices:**
   On `Chapman-Shaoxing` (where upstream `LAFB/LPFB -> LBBB` taxonomy collapse demands
   representation shift), `L3 Linear` trails `L5_fair_es_bcts` by `-0.0043` AUROC
   (`p_holm = 0.012`), `L4_arm_S_fixed` by `-0.0055`, and `L4_arm_S_es_bcts` by
   `-0.0051`, demonstrating a real representation-shift gain from LoRA. On `Ningbo`
   (cleaner 5-class taxonomy, `K = 1`), `L3` (`0.9922`) matches `L5_fair_es_bcts`
   (`0.9921`, `p_holm = 1.0`).
4. **High-budget SSL-unseen CNN ceiling (`Ningbo`, `K = 1`):**
   On the single `N = 16,664` `Ningbo` draw (`K = 1`, point estimate without replicate
   variance), clean-room 100% SSL-unseen `XResNet1D101` with Fair ES+BCTS reaches
   **`0.9942` AUROC** and **`|CITL| = 0.1964`**, comparable to SSL-pretrained
   `ECG-JEPA L4` (`0.9941`) when abundant target labels are available.

---

## 2. Experiment 5B: Multi-Seed `PTB-XL` Source Training (`S = 3` Seeds) and Third Clean-Room Architecture (`InceptionTime1D`, 100% SSL-Unseen)

To quantify source-initialization variance and test whether the core `L0 -> L2 -> L3`
phenomena generalize beyond a single CNN and ViT, Experiment 5B trained and evaluated
**9 source checkpoints** across 3 seeds (`42, 137, 2026`, reusing verified `seed = 42`
checkpoints for `XResNet1D101` and `ECG-JEPA FT`) and 3 distinct architectural families:
clean-room MIT **`InceptionTime1D`** (`918,534` params, 100% SSL-unseen, 93x smaller
than `ECG-JEPA`), clean-room MIT **`XResNet1D101`** (`33.0M` params, 100% SSL-unseen),
and **`ECG-JEPA FT`** (`85.4M` params, SSL-seen on China).

Full tables: [phase5b_multiseed_checkpoints.md](tables/phase5b_multiseed_checkpoints.md),
[phase5b_multiseed_summary.md](tables/phase5b_multiseed_summary.md), and
[phase5b_multiseed_runs.md](tables/phase5b_multiseed_runs.md).

![Phase 5B Multi-Seed Source Training Across 3 Model Families](figures/phase5b_multiseed_3arch.png)

### Three-Seed Source and Cross-Hospital Summary (`S = 3` Seeds: `42, 137, 2026`)

| Eval Cohort | Model Family (SSL Status on Target) | Method (Budget) | Macro-AUROC (Mean +/- SD) | Macro-AUPRC | Brier | Macro `\|CITL\|` (Mean +/- SD) | Ningbo `af_or_afl` AUROC |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- | ---: |
| `PTB-XL (test)` | `ECG-JEPA` (`85.4M`) | `L0` (`0`) | **0.9858 +/- 0.0002** | **0.8101** | **0.0118** | 0.8456 +/- 0.0919 | n/a |
| `PTB-XL (test)` | `XResNet1D101` (`33.0M`, unseen) | `L0` (`0`) | 0.9833 +/- 0.0005 | 0.8047 | 0.0133 | 0.9715 +/- 0.3214 | n/a |
| `PTB-XL (test)` | `InceptionTime1D` (`0.92M`, unseen) | `L0` (`0`) | 0.9811 +/- 0.0013 | 0.7742 | 0.0144 | **0.8035 +/- 0.2285** | n/a |
| `Chapman-Shaoxing` | `ECG-JEPA` (SSL-seen) | `L0` (`0`) | 0.9613 +/- 0.0037 | 0.8033 | 0.0661 | 1.8268 +/- 0.5966 | n/a |
| `Chapman-Shaoxing` | `ECG-JEPA` (SSL-seen) | `L2 BCTS` (`256`) | 0.9613 +/- 0.0037 | 0.8033 | 0.0222 | 0.5599 +/- 0.0397 | n/a |
| `Chapman-Shaoxing` | `ECG-JEPA` (SSL-seen) | `L3 Linear` (`pool`) | 0.9877 +/- 0.0019 | 0.8754 | 0.0109 | 0.1983 +/- 0.0163 | n/a |
| `Chapman-Shaoxing` | `ECG-JEPA` (SSL-seen) | `L4 Arm S` (`pool`) | **0.9907 +/- 0.0033** | **0.8891** | **0.0096** | 0.3032 +/- 0.0485 | n/a |
| `Chapman-Shaoxing` | `XResNet1D101` (SSL-unseen) | `L0` (`0`) | 0.9615 +/- 0.0042 | 0.7858 | 0.0694 | 2.3867 +/- 0.7896 | n/a |
| `Chapman-Shaoxing` | `XResNet1D101` (SSL-unseen) | `L2 BCTS` (`256`) | 0.9615 +/- 0.0042 | 0.7858 | 0.0240 | 0.4525 +/- 0.0596 | n/a |
| `Chapman-Shaoxing` | `XResNet1D101` (SSL-unseen) | `L3 Linear` (`pool`) | 0.9796 +/- 0.0026 | 0.8518 | 0.0134 | 0.1907 +/- 0.0374 | n/a |
| `Chapman-Shaoxing` | `InceptionTime1D` (SSL-unseen) | `L0` (`0`) | 0.9591 +/- 0.0068 | 0.7667 | 0.0640 | 2.1993 +/- 0.2452 | n/a |
| `Chapman-Shaoxing` | `InceptionTime1D` (SSL-unseen) | `L2 BCTS` (`256`) | 0.9591 +/- 0.0068 | 0.7667 | 0.0261 | 0.4212 +/- 0.0957 | n/a |
| `Chapman-Shaoxing` | `InceptionTime1D` (SSL-unseen) | `L3 Linear` (`pool`) | 0.9839 +/- 0.0023 | 0.8470 | 0.0161 | **0.1685 +/- 0.0111** | n/a |
| `Ningbo` | `ECG-JEPA` (SSL-seen) | `L0` (`0`) | 0.9867 +/- 0.0036 | 0.8479 | 0.0708 | 1.6704 +/- 0.1527 | 0.9781 |
| `Ningbo` | `ECG-JEPA` (SSL-seen) | `L2 BCTS` (`256`) | 0.9867 +/- 0.0036 | 0.8479 | 0.0180 | 0.3962 +/- 0.1385 | 0.9781 |
| `Ningbo` | `ECG-JEPA` (SSL-seen) | `L3 Linear` (`pool`) | 0.9935 +/- 0.0013 | 0.9118 | 0.0081 | 0.2455 +/- 0.0229 | 0.9781 |
| `Ningbo` | `ECG-JEPA` (SSL-seen) | `L4 Arm S` (`pool`) | **0.9937 +/- 0.0007** | **0.9214** | **0.0067** | 0.2803 +/- 0.0880 | **0.9831** |
| `Ningbo` | `XResNet1D101` (SSL-unseen) | `L0` (`0`) | 0.9759 +/- 0.0028 | 0.8160 | 0.0743 | 2.2332 +/- 0.6628 | 0.9811 |
| `Ningbo` | `XResNet1D101` (SSL-unseen) | `L2 BCTS` (`256`) | 0.9759 +/- 0.0028 | 0.8160 | 0.0205 | 0.1913 +/- 0.0438 | 0.9811 |
| `Ningbo` | `XResNet1D101` (SSL-unseen) | `L3 Linear` (`pool`) | 0.9921 +/- 0.0007 | 0.9060 | 0.0093 | 0.2105 +/- 0.0039 | 0.9811 |
| `Ningbo` | `InceptionTime1D` (SSL-unseen) | `L0` (`0`) | 0.9751 +/- 0.0006 | 0.8133 | 0.0664 | 1.7501 +/- 0.1637 | 0.9722 |
| `Ningbo` | `InceptionTime1D` (SSL-unseen) | `L2 BCTS` (`256`) | 0.9751 +/- 0.0006 | 0.8133 | 0.0227 | 0.2401 +/- 0.1112 | 0.9722 |
| `Ningbo` | `InceptionTime1D` (SSL-unseen) | `L3 Linear` (`pool`) | 0.9884 +/- 0.0007 | 0.8875 | 0.0137 | **0.1354 +/- 0.0225** | 0.9722 |

### Key Conclusions from Experiment 5B

1. **Tight multi-seed stability across all three architectures:** Source-training
   variance on `PTB-XL` fold 10 is tiny (`SD = 0.0002` for `ECG-JEPA`, `0.0005` for
   `XResNet1D101`, `0.0013` for `InceptionTime1D`), confirming that Phase 2 to Phase 4
   rankings are reproducible across independent initializations.
2. **Mean calibration collapse and 7-parameter `L2 BCTS` rescue are architecture-invariant:**
   Every architecture, including compact 0.92M-parameter 100% SSL-unseen
   `InceptionTime1D`, suffers severe zero-shot calibration failure (`|CITL| = 1.67 to
   2.39`), fails to recover under label-free `L1` (`EM` / `AdaBN`), and cuts mean
   `|CITL|` **3.3x to 11.7x** under 7-parameter `L2 BCTS` at `N = 256` across all 3
   seeds. Descriptively, cross-seed `|CITL|` SD was smaller after `BCTS` (`2.6x to 15x`
   on `Chapman-Shaoxing`; `1.10x`, `1.47x`, and `15.1x` on `Ningbo`), though with
   `S = 3` seeds (`df = 2`, `F(2,2)` variance ratio uncertainty ~39x) cross-seed SD
   reduction is descriptive only and not statistically distinguishable from `1.0`.
3. **Quantifying the SSL-seen vs. SSL-unseen transfer gap directly:**
   On `Ningbo` (SSL-seen for `ECG-JEPA`), `ECG-JEPA L0` starts `+0.0108` AUROC ahead of
   SSL-unseen `XResNet1D101` (`0.9867` vs. `0.9759`) and `+0.0116` ahead of
   `InceptionTime1D` (`0.9751`). Once adapted at `N = pool`, SSL-unseen `XResNet1D101`
   narrows the gap to `0.0014` (`0.9921` vs. `0.9935` `L3`) and matches `ECG-JEPA L4`
   under Fair `L5 + BCTS` (`0.9942` vs. `0.9941`). Meanwhile, compact `0.92M`
   `InceptionTime1D` achieves the lowest adapted `|CITL|` on both `Chapman` (`0.1685`)
   and `Ningbo` (`0.1354`), establishing a lightweight, 100% SSL-unseen clinical baseline.
