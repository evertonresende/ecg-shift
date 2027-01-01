<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/ecg-shift-lockup-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/brand/ecg-shift-lockup-light.svg">
    <img alt="ecg-shift" src="assets/brand/ecg-shift-lockup-light.svg" height="44">
  </picture>
</h1>

Benchmark for cross-hospital 12-lead ECG distribution shift, label-budgeted domain
adaptation, clinical utility/fairness auditing, and `wfdb` v7 FLAC (`#1090`) lossless
storage validation.

- **Technical Write-Up (Blog, EN / PT):** [evertonresende.com/en/blog/ecg-shift-cross-hospital-ecg-adaptation](https://evertonresende.com/en/blog/ecg-shift-cross-hospital-ecg-adaptation) · [PT-BR](https://evertonresende.com/blog/ecg-shift-cross-hospital-ecg-adaptation)
- **Track A Manuscript (Clinical-Methodological Study, IMRaD + Limitations):** [reports/manuscript.md](reports/manuscript.md)
- **Track B Storage Validation Package (`MIT-LCP/wfdb-python#1090`, merged):** [reports/track_b_wfdb_flac_report.md](reports/track_b_wfdb_flac_report.md) · [docs/wfdb_pr1090_benchmark_comment.md](docs/wfdb_pr1090_benchmark_comment.md)
- **Pre-Registration Protocol (Repo-Local Gate 2 Lock):** [PROTOCOL.md](PROTOCOL.md) · [configs/frozen_g12ec_lock.json](configs/frozen_g12ec_lock.json)
- **CC BY 4.0 Source Checkpoints (Hugging Face):** [evertonresende/ecg-shift](https://huggingface.co/evertonresende/ecg-shift) (pinned revision `b15d47dffde9e799cd3120a35edd9452510780d9`) · [docs/model_cards/source_checkpoints_model_card.md](docs/model_cards/source_checkpoints_model_card.md)
- **Archival Release & Zenodo DOI (`v1.0.0`):** [10.5281/zenodo.25852878](https://doi.org/10.5281/zenodo.25852878) · Concept DOI [10.5281/zenodo.25852877](https://doi.org/10.5281/zenodo.25852877)
- **TRIPOD+AI & Reproducibility Docs:** [docs/tripod_ai_checklist.md](docs/tripod_ai_checklist.md) · [docs/data_availability_and_reproducibility.md](docs/data_availability_and_reproducibility.md)

## Scope

`ecg-shift` evaluates **82,293 clinical 12-lead ECGs** across five hospital cohorts
(`PTB-XL`, `Chapman-Shaoxing`, `Ningbo`, `G12EC`, and `MIMIC-IV-ECG`) along two tracks:

- **Track A (Cross-Hospital ECG Shift & Label-Budgeted Adaptation, 100% CC BY 4.0):**
  Separates hospital label-policy shift from acquisition signal shift and evaluates a
  strictly label-accounted adaptation ladder (`L0` to `L5`) from `PTB-XL` (source) to
  `Chapman-Shaoxing` (primary dev target, **SSL-seen** for `ECG-JEPA`), `Ningbo`
  (label-policy diagnostic cohort with `AF` masked + `af_or_afl`, **SSL-seen** for
  `ECG-JEPA`), and `G12EC` (locked single-pass external test, **strictly SSL-unseen and
  label-unseen** for all models). Clean-room CNN architectures (`XResNet1D101` and
  `InceptionTime1D`) are **100% SSL-unseen** across all target hospitals.
- **Track B (Standalone Engineering Study: `wfdb` v7 FLAC Format `516`, `MIT-LCP/wfdb-python#1090` merged):**
  Independently validates bit-exact, mask-exact, and metadata-exact roundtrips,
  compression ratio, multi-codec comparisons (`16`, `212`, `gzip`, `zstd`, `516`, FLAC
  levels), and warm vs. cold-cache (`POSIX_FADV_DONTNEED`) decode latency across all
  **21,799** `PTB-XL` records and a deterministic **5,000-subject** `MIMIC-IV-ECG`
  subset (`seed=42`). Track B is packaged separately from the Track A manuscript in
  [reports/track_b_wfdb_flac_report.md](reports/track_b_wfdb_flac_report.md) and
  [docs/wfdb_pr1090_benchmark_comment.md](docs/wfdb_pr1090_benchmark_comment.md).

## Key Empirical Results

1. **Pre-Registered Locked External Evaluation on `G12EC` (`n = 10,277` QA-valid, strictly SSL-unseen, [reports/phase4_g12ec_report.md](reports/phase4_g12ec_report.md)):**
   - Executed strictly once after repo-local Gate 2 cryptographic freeze (tamper-evident
     in git history prior to external Zenodo archival; release `v1.0.0` archived at
     [10.5281/zenodo.25852878](https://doi.org/10.5281/zenodo.25852878),
     [phase4_g12ec_audit_receipt.json](reports/tables/phase4_g12ec_audit_receipt.json),
     enriched hash addendum [phase4_g12ec_audit_receipt_v2.json](reports/tables/phase4_g12ec_audit_receipt_v2.json)).
   - **All four pre-registered primary hypotheses confirmed** (strictly separated
     6-test primary Holm-Bonferroni family at `B = 1,000` / `B = 2,500`,
     [g12ec_primary_preregistered_hypotheses.md](reports/tables/g12ec_primary_preregistered_hypotheses.md)):
     - `H1`: inductive `L1` lowers `|CITL|` (`-0.102` EM, `-0.451` AdaBN+EM; `p_holm = 0.00999` / `0.0040`).
     - `H2`: 7-parameter `L2 BCTS` at `N = 256` slashes `|CITL|` 4.2x (`1.866 -> 0.439`, `-1.427`; `p_holm = 0.00999` / `0.0040`).
     - `H3`: source-initialized `L4 Arm S` beats backbone-direct `Arm B` (`+0.0719` AUROC at `N = 256`, `+0.0052` at `N = 1,024`; `p_holm = 0.00999` / `0.0040`).
     - `H4`: `L4 Arm S` (`446,982` params, `0.52%` of encoder, `fp32` merge diff `<= 3.81e-06`) is **confirmed non-inferior** to `85.4M`-param `L5 Full FT` against margin `-0.010` (`delta = +0.0048`, 95% two-sided CI `[+0.0026, +0.0070]`, 1-sided lower bound `+0.0031`, `p_holm = 0.00599` / `0.0024`).
   - **Pareto frontier `L2 -> L3 -> L4` (exploratory, [g12ec_exploratory_comparisons.md](reports/tables/g12ec_exploratory_comparisons.md)):**
     Frozen-feature `L3 Linear` (`4,614` params) matches `L4 Arm S` on AUROC across
     `N = 256`, `N = 1,024`, and `N = pool` (`p_holm = 0.098 / 0.867 / 0.867`),
     achieves the lowest `|CITL|` at `pool` (`0.0741` vs. `0.1087`), and already beats
     fixed-schedule `L5` (`+0.0042`, `p_holm = 0.0096`), whereas `L4 Arm S` leads at
     `pool` in AUPRC (`0.8745`), Brier (`0.0166`), F1 (`0.8281`, 95% CI `[0.8156,
     0.8395]`), and label-rich 5-fold OOF `Sens@Spec=95%` (evaluated on the holdout
     outside budget `N`: `0.9364`, 95% CI `[0.9274, 0.9450]`, achieved Spec `0.9497`).
   - **Fair `L5` ablation & 3-seed / 3-architecture verification on dev cohorts ([reports/phase5_mit_upgrades_report.md](reports/phase5_mit_upgrades_report.md)):**
     Pairing budget-matched `85/15` internal early stopping + 3-config LR/WD grid with
     **post-hoc `BCTS`** (`L5_fair_es_bcts`) significantly rescues `L5` calibration
     relative to fixed-schedule `L5_fixed_8ep` (`|CITL|` `-0.362` on `Chapman`, `-0.642`
     on `Ningbo`, `p_holm = 0.012`; slope error down 3.0x to 6.8x; early stopping alone
     worsens `|CITL|`, with descriptive raw-to-BCTS drops of `-0.494` / `-0.737`), yet
     191x-smaller `L4 Arm S` maintains AUROC parity (`Chapman`: `L4_fixed` `0.9918`
     `p_holm = 0.104`, `L4_es_bcts` `0.9914` `p_holm = 0.486` vs. `0.9905`; `Ningbo`
     `K = 1`: `L4_es_bcts` `0.9941` vs. `0.9921`, `p_holm = 0.749`) and superior slope
     calibration on `Chapman` (`|Slope - 1| = 0.078` vs. `0.137`). Across 3 source seeds
     (`42, 137, 2026`) and 3 architectures including compact `0.92M`-param 100%
     `SSL-unseen` `InceptionTime1D`, `PTB-XL` source SD is `0.0002 to 0.0013` and
     7-parameter `L2 BCTS (N = 256)` slashes mean `|CITL|` 3.3x to 11.7x universally
     across every architecture.
2. **Mechanistic Separation of Label-Policy Shift vs. Signal Shift ([reports/phase1_report.md](reports/phase1_report.md), [reports/phase2_report.md](reports/phase2_report.md), [reports/phase3_report.md](reports/phase3_report.md)):**
   - Objective `wfdb.processing.xqrs` HR (validated on `4,995` `MIMIC-IV-ECG` subjects:
     Spearman `rho = 0.9806`, median AE `0.52 bpm`) proved a ~7 bpm `SB` threshold
     shift (`PTB-XL` median `48.5 bpm` vs. `55.8` to `55.9 bpm` in China), accounting
     for **`93.6%` (`G12EC`) to `96.0%` (`Chapman`)** of all zero-shot `SB` false
     negatives inside `50 to 60 bpm`.
   - Uncovered five real upstream PhysioNet data integrity defects: `Chapman-Shaoxing`
     `LAFB`/`LPFB -> LBBB (164909002)` collapse (`34/205` impossible `LBBB + RBBB`
     co-labels vs. `0%` elsewhere), `Ningbo` `AF -> AFL` collapse (`0` `AF`, `7,615`
     `AFL`), `1,576` `Ningbo` pediatric limb-only records with flat precordials,
     `G12EC` off-by-one `RECORDS` group files, and `aVF`/`aVL` swap in **5,000 / 5,000
     (100.0%)** `MIMIC-IV-ECG` records.
   - Exploratory **Decision Curve Analysis** (`B = 1,000` record-clustered bootstrap
     95% CIs; `patient_id = record_id` on `Chapman` and `G12EC` where upstream patient
     IDs are absent) shows zero-shot `JEPA L0` yields strictly lower Net Benefit than
     Treat-All on `SB` at low thresholds (`p_t = 0.05`: `NB = 0.0777` `[0.0716, 0.0833]`
     vs. `Treat All = 0.1189`, gain `-0.0411` `[-0.0475, -0.0350]`), immediately
     reversed above Treat-All by 7-parameter `L2 BCTS` (`NB = 0.1419` `[0.1335,
     0.1503]`) and maximized by `L4 Arm S` (`NB = 0.1597` `[0.1511, 0.1679]` at
     `p_t = 0.05`, declining to `0.1450` `[0.1361, 0.1532]` at `p_t = 0.50`), with
     exploratory demographic subgroup fairness (`Macro-AUROC` 95% CIs; `|CITL|` point
     estimates) audited across sex and age bands (`<50`, `50-69`, `>=70`).
3. **Track B Standalone Storage Validation (`wfdb` v7 FLAC `516`, `MIT-LCP/wfdb-python#1090` merged; [reports/track_b_wfdb_flac_report.md](reports/track_b_wfdb_flac_report.md)):**
   - **26,799 / 26,799 (100.0%)** measured bit-exact and mask-exact roundtrips with 100%
     compliant 2-file 12-lead splitting: `PTB-XL` **3.424x** (`4.70 bits/sample`,
     `2,507.3 -> 732.4 MiB`, `p99 read = 5.41 ms`) and `MIMIC-IV-ECG` (`n = 5,000` unique
     subjects) **4.331x** (`3.71 bits/sample`, `575.2 -> 132.8 MiB`, `p99 read = 7.42 ms`).
     Extrapolating from the `5,000` measured unique subjects yields a **projected**
     archive reduction across all `800,035` `MIMIC-IV-ECG 1.0` records from `96.51 GB`
     to `22.28 GB` lossless (95% bootstrap CI `[22.17, 22.39] GB`, `76.91%` savings
     `[76.80%, 77.02%]`, [track_b_mimic_projection_ci.md](reports/tables/track_b_mimic_projection_ci.md)).
   - **Multi-codec & cold-cache benchmark (`n = 2,000`, [track_b_codec_comparison_summary.md](reports/tables/track_b_codec_comparison_summary.md)):**
     `40.9%` of `PTB-XL` records (`409 / 1,000`) and `0.2%` of `MIMIC` (`2 / 1,000`)
     exceed legacy 12-bit signed `wfdb 212` range (`wfdb` safely rejects them with
     `ValueError`, leaving `591` and `998` writable), whereas `wfdb_flac_516` achieves
     **`100.0%`** bit, mask, and metadata exactness at `1.83x` smaller size than
     `zstd-3` on `PTB-XL` (`1.51x` on `MIMIC`) with advisory **cold-cache
     (`POSIX_FADV_DONTNEED`)** read p50 `4.01 ms` / p99 `5.73 to 5.88 ms` (`+0.35 to
     +0.39 ms` over warm cache; ~`2.0 ms` end-to-end WFDB read pipeline difference vs.
     raw `soundfile` FLAC `1.84 to 1.98 ms`).

## Repository Layout

- `src/ecg_shift/`: core MIT library (`constants.py`, `protocol.py`, `data/`, `cohort/`, `models/` including clean-room `XResNet1D101`, `InceptionTime1D`, and `ECGJEPAEncoder`, `training/`, `evaluation/` including `clinical.py`)
- `configs/`: Gate 2 frozen config (`frozen_g12ec.yaml`) and SHA-256 lock (`frozen_g12ec_lock.json`)
- `scripts/`: reproducible CLI runners for Phases 1 to 5, read-only reanalysis, and publication figures
- `notebooks/`: Phase 0 Colab Gate 0 check notebook (`00_colab_phase0_t4_check.ipynb`; Phases 1 to 5 execute via CLI scripts in `scripts/`)
- `tests/`: pytest unit, negative, and metadata/codec edge-case suite
- `reports/`: Track A clinical-methodological manuscript (`manuscript.md`), standalone Track B report (`track_b_wfdb_flac_report.md`), phase audit reports, tables (`reports/tables/`), and figures (`reports/figures/`)
- `docs/`: TRIPOD+AI checklist, Model Cards, Data Availability & Reproduction guide, and standalone `wfdb-python#1090` validation comment package
- `assets/brand/`: monochrome vector and PNG brand assets (marks, adaptive light/dark README lockups, favicon, 512x512 avatars, and 1200x630 social preview)

## Setup & Verification

Local CPU environment (no PyTorch or CUDA required):

```sh
uv sync --locked --group dev
uv run ruff format --check .
uv run ruff check .
uv run python scripts/run_phase4_g12ec.py --check-gate-only
uv run pytest -v
```

Google Colab GPU environment (T4, L4, A100, or H100): see
[docs/data_availability_and_reproducibility.md](docs/data_availability_and_reproducibility.md)
for exact Phase 0 to Phase 5 commands.

## Licenses & Non-Clinical Notice

- Code: MIT License ([LICENSE](LICENSE)). No GPL-3.0 code copied.
- Model weights: 100% CC BY 4.0 lineage (`PTB-XL 1.0.3` +
  upstream `ECG-JEPA` pretrained strictly on CC BY 4.0 `ecg-arrhythmia 1.0.0` and
  `CODE-15%`). Six verified `.safetensors` source checkpoints (all 3 canonical Phase 2
  `seed = 42` checkpoints powering Phases 2 to 4 and locked `G12EC`, plus all 3
  `InceptionTime1D` seeds) are publicly hosted on Hugging Face at
  [evertonresende/ecg-shift](https://huggingface.co/evertonresende/ecg-shift) (pinned
  revision `b15d47dffde9e799cd3120a35edd9452510780d9`; automatic one-click gated
  acknowledgment of the non-clinical research notice on Hugging Face); 4 supplementary Phase 5B
  multi-seed runs (`XResNet1D101` and `ECG-JEPA FT` seeds `137, 2026`) were not archived
  and remain documented by historical SHA-256 and reproducible via script (non-bit-exact).
  See [docs/model_cards/source_checkpoints_model_card.md](docs/model_cards/source_checkpoints_model_card.md).
  `MIMIC-IV-ECG` (ODbL v1.0) is restricted strictly to storage benchmarks and
  non-training diagnostics.
- **Non-Clinical Notice:** This software and its outputs are for research and
  engineering benchmarking only. It is not a medical device and must not be used for
  clinical diagnosis, triage, or patient care.
