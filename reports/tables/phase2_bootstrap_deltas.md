| eval_cohort      | model_a         | model_b                  | metric      |   value_a |   value_b |        delta |       ci_low |     ci_high |    p_value |   n_boot_valid |
|:-----------------|:----------------|:-------------------------|:------------|----------:|----------:|-------------:|-------------:|------------:|-----------:|---------------:|
| PTB-XL (test)    | xresnet1d101_L0 | ecg_jepa_ft_L0           | macro_auroc | 0.982852  | 0.986116  |  0.00326424  |  0.00110549  |  0.00546496 | 0.003996   |           1000 |
| Chapman-Shaoxing | xresnet1d101_L0 | ecg_jepa_ft_L0           | macro_auroc | 0.963567  | 0.955059  | -0.00850794  | -0.0146272   | -0.00250035 | 0.00599401 |           1000 |
| Chapman-Shaoxing | ecg_jepa_lp_L0  | ecg_jepa_ft_L0           | macro_auroc | 0.955686  | 0.955059  | -0.000626731 | -0.00384931  |  0.00251813 | 0.727273   |           1000 |
| Chapman-Shaoxing | xresnet1d101_L0 | xresnet1d101_L1_adabn    | macro_auroc | 0.963567  | 0.962155  | -0.00141209  | -0.00242659  | -0.00025551 | 0.023976   |           1000 |
| Chapman-Shaoxing | ecg_jepa_ft_L0  | ecg_jepa_ft_L1_em        | macro_brier | 0.0669861 | 0.0599401 | -0.00704595  | -0.00747081  | -0.00665375 | 0.001998   |           1000 |
| Chapman-Shaoxing | xresnet1d101_L0 | xresnet1d101_L1_adabn_em | macro_brier | 0.0755445 | 0.0765722 |  0.00102775  |  0.000760726 |  0.00130913 | 0.001998   |           1000 |
| Ningbo (5-class) | xresnet1d101_L0 | ecg_jepa_ft_L0           | macro_auroc | 0.977262  | 0.983266  |  0.00600434  |  0.0034956   |  0.00882999 | 0.001998   |           1000 |
