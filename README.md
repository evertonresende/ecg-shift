# ecg-shift

Benchmark for cross-hospital 12-lead ECG distribution shift, label-budgeted domain
adaptation, and `wfdb` v7 FLAC (`#1090`) lossless storage validation.

## Scope

The repository covers two tracks:

- **Track A (Cross-hospital ECG shift and label-budgeted adaptation, 100% CC BY 4.0):**
  Separates hospital label-policy shift from acquisition/hardware signal shift and
  evaluates adaptation (`L0` to `L5`) under strict target label accounting across
  `PTB-XL` (source), `Chapman-Shaoxing` (primary development target, 6 primary
  classes), `Ningbo` (separate label-policy diagnostic cohort with `AF` masked plus
  `af_or_afl` sensitivity), and `G12EC` (locked single-pass external test gated by
  `PROTOCOL.md` and `configs/frozen_g12ec.yaml`).
- **Track B (`wfdb` v7 FLAC format `516`, `MIT-LCP/wfdb-python#1090`):**
  Validates bit-exact and mask-exact roundtrips, lossless compression ratio, and
  encode/decode tail latency across all **21,799** `PTB-XL` records and a deterministic
  **5,000-subject** `MIMIC-IV-ECG` subset (`seed=42`).

## Key Empirical Results Completed (All Phases: 0, 1, Track B, 2, 3, and Locked Phase 4)

- **Phase 0 Audit ([reports/phase0_audit.md](reports/phase0_audit.md)):**
  Verified `ECG-JEPA` license/provenance (`sehunfromdaegu/ECG_JEPA` MIT, `multiblock_epoch100.pth`
  SHA-256 pinned, `0.00e+00` numerical parity live on Colab Tesla T4), ADC gain
  (`200 ADU/mV` on MIMIC vs. `1000 ADU/mV` elsewhere), `aVF`/`aVL` swap in 40/40
  MIMIC headers, zero-likelihood rhythm SCP keys in PTB-XL, and `Ningbo` `AF` collapse
  into `AFL`.
- **Track B Storage Validation ([reports/track_b_wfdb_flac_report.md](reports/track_b_wfdb_flac_report.md)):**
  **26,799 / 26,799 (100.0%) bit-exact and mask-exact** roundtrips with 100% compliant
  2-file 12-lead FLAC splitting (`_0.dat`, `_1.dat`):
  - `PTB-XL` (`21,799`): **3.424x** lossless (`4.70 bits/sample`, 70.79% savings,
    `2,507 -> 732 MiB`, `p99 read = 5.41 ms`), scaling monotonically with QRS density
    from `SB` (`3.854x`) to `STach` (`3.110x`).
  - `MIMIC-IV-ECG` (`5,000`): **4.331x** lossless (`3.71 bits/sample`, 76.91% savings,
    `575 -> 133 MiB`, `p99 read = 7.42 ms`), revealing a +60% bimodal hardware split
    (`0.0005-150 Hz`: `6.537x` vs. `0.005-150 Hz`: `4.080x`) and projecting ~96.5 GB to
    ~22.3 GB across the full 800,035-record archive.
- **Phase 1 Shift & QA Diagnostics ([reports/phase1_report.md](reports/phase1_report.md)):**
  - Audited **82,293 clinical ECGs** across five hospitals (catching upstream PhysioNet
    off-by-one `G12EC` `RECORDS` boundaries and 2 malformed `ecg-arrhythmia` headers).
  - Signal QA uncovered **1,576 (4.52%)** incomplete-lead `Ningbo` records (965 with
    all six precordial leads `V1..V6` flat/zero; median age 12 years, 56.5% pediatric).
  - Objective `wfdb.processing.xqrs` heart rate (validated on `4,995` MIMIC subjects:
    Spearman `rho = 0.9806`, median AE `0.52 bpm`) proved a ~7 bpm annotation-boundary
    shift on `SB`: `PTB-XL` labels `SB` at median `48.5 bpm` (leaving `16.30%` of `NSR`
    below `60 bpm`), whereas `Chapman-Shaoxing` (`55.8 bpm`) and `Ningbo` (`55.9 bpm`)
    enforce `< 60 bpm` strictly (`< 1.3%` of `NSR` below `60 bpm`).
- **Phase 2 Source Baselines, Zero-Shot Shift & Site Probe ([reports/phase2_report.md](reports/phase2_report.md)):**
  - On `PTB-XL` internal test (`n = 2,198`), `ECG-JEPA (FT)` reaches `0.9861`
    macro-AUROC (`+0.0033` over clean-room `XResNet1D101` `0.9829`, `p = 0.0040`), and
    frozen `ECG-JEPA (SSL+LP)` reaches `0.9860` (`ECE = 0.0074`, `|CITL| = 0.2004`).
  - Zero-shot `SB` transfer preserves ranking (`AUROC = 0.985` to `0.992`) while
    suffering catastrophic miscalibration (`CITL = +5.44` to `+7.83`, `ECE = 0.32` to
    `0.36`) from the 50 to 60 bpm policy shift.
  - Uncovered an upstream SNOMED-CT collapse in `ecg-arrhythmia 1.0.0`
    (`ConditionNames_SNOMED-CT.csv` maps `LFBBB`/LAFB and `LBBBB`/LPFB onto `164909002`
    `LBBB`, causing `34/205` impossible `LBBB + RBBB` co-labels in `Chapman-Shaoxing`
    vs. `0.0%` in `PTB-XL`, `Ningbo`, and `G12EC`) that explains 100% of the Chapman
    `LBBB` AUROC drop (`0.810` vs. `0.994` on `Ningbo`).
  - Frozen 4-hospital site probe (`n = 4,000`, chance `25%`) identifies hospital origin
    at **`68.3%` accuracy (`0.8917` OvR AUROC)** for `ECG-JEPA (SSL)`, **`66.5%`
    (`0.8824`)** for `ECG-JEPA (FT)`, and **`62.9%` (`0.8471`)** for `XResNet1D101`.
- **Phase 3 Label-Budgeted Adaptation Ladder ([reports/phase3_report.md](reports/phase3_report.md)):**
  - Across `176` strict label-accounted runs on `Chapman-Shaoxing` and `Ningbo`: `L2
    BCTS` (`7` params, `N = 256`) slashes `|CITL|` 4.8x (`2.501 -> 0.523`,
    `p_holm = 0.016`) and lifts `50 to 60 bpm` `SB` sensitivity 49x (`1.90% -> 92.63%`,
    resolving `96.04%` of zero-shot `SB` FN).
  - Source-initialized `L4 Arm S` (`446,982` params, `0.52%` of encoder, `fp32` merge
    diff `<= 7.63e-06`) beats backbone-direct `Arm B` by `+0.0583` AUROC at `N = 256`,
    improves masked-class `Ningbo af_or_afl` (`0.9747 -> 0.9892`) with zero `AF` labels,
    and beats `L5 Full FT` (`0.9920` vs. `0.9908`, `p_holm = 0.034`) with 2.6x lower
    `|CITL|`.
- **Phase 4 Locked Single-Pass External Evaluation on `G12EC` ([reports/phase4_g12ec_report.md](reports/phase4_g12ec_report.md)):**
  - Executed strictly once after Gate 2 cryptographic freeze
    ([configs/frozen_g12ec_lock.json](configs/frozen_g12ec_lock.json), audit receipt
    [phase4_g12ec_audit_receipt.json](reports/tables/phase4_g12ec_audit_receipt.json),
    `10,277 / 10,344` QA-valid records).
  - **All four pre-registered hypotheses confirmed (`p_holm = 0.014`):** `H1`
    inductive `L1` (`|CITL| -0.102` EM, `-0.451` AdaBN+EM), `H2` `L2 BCTS` at `N = 256`
    (`|CITL| 1.866 -> 0.439`, `-1.427`), `H3` `L4 Arm S` vs. `Arm B` (`+0.0719` AUROC
    at `N = 256`, `+0.0052` at `N = 1,024`), and `H4` `L4 Arm S` (`0.9773` AUROC,
    `|CITL| = 0.109`, `fp32` merge diff `<= 3.81e-06`) strictly beating BOTH `ECG-JEPA
    L5 Full FT` (`0.9725`, `+0.0048`, 95% CI `[+0.0028, +0.0068]`, non-inferiority
    passed) and `XResNet1D101 L5 Full FT` (`0.9726`, `+0.0047`).
  - Replicated the `SB` `50 to 60 bpm` policy-zone mechanism on US data (`93.57%` of
    `L0` `SB` FN) and verified robustness across `age >= 18` (`|delta| <= 0.0001`) and
    `has_rhythm_label == 1` (`n = 2,891`, `L4 Arm S pool = 0.9796`).

## Repository Layout

- `src/ecg_shift/`: core package (`constants.py`, `protocol.py`, `data/`, `cohort/`,
  `models/`, `training/`, `evaluation/`)
- `configs/`: frozen G12EC pre-registration config (`configs/frozen_g12ec.yaml`)
- `scripts/`: reproducible CLI runners (`run_phase1_colab.py`, `analyze_track_b_flac.py`,
  `run_phase2_colab.py`, `run_phase3_colab.py`, `run_phase4_g12ec.py`)
- `notebooks/`: Colab execution notebooks
- `tests/`: pytest unit and negative test suite (CPU + GPU-guarded tests)
- `reports/`: audit reports, tables (`reports/tables/`), and figures (`reports/figures/`)
- `PROTOCOL.md`: pre-registration protocol for locked external evaluation on `G12EC`
- `PLAN.md`: consolidated project roadmap (in Portuguese)

## Setup

Local CPU environment (no PyTorch or CUDA):

```sh
uv sync --group dev
```

Google Colab GPU environment (T4, L4, or H100; preserves Colab's preinstalled CUDA
PyTorch stack and stages checkpoints on local `/content/` NVMe):

```sh
bash scripts/colab_bootstrap.sh
```

## Checks

```sh
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

## Licenses

- Code in this repository is licensed under the MIT License (see `LICENSE`).
- Datasets keep their upstream licenses: `PTB-XL`, `Chapman-Ningbo`, and `G12EC` are
  CC BY 4.0; `MIMIC-IV-ECG` is ODbL v1.0 and is restricted here strictly to storage
  benchmarks and non-training diagnostics (never used to train published model weights).
- Pretrained `ECG-JEPA` backbone attribution: upstream repository
  `sehunfromdaegu/ECG_JEPA` (commit `d937ad2c`, MIT License), paper
  `arXiv:2410.08559v5` (CC BY 4.0), and released checkpoint
  `multiblock_epoch100.pth` (`341,551,405` bytes, SHA-256
  `61334869f905a7d6de32bc573c60024eaf6efba7c35c0e45fc2ea7d52b6ff66e`), pretrained
  strictly on CC BY 4.0 data (`ecg-arrhythmia 1.0.0` and `CODE-15%`). Upstream
  `ptbxl_utils.py` (derived from GPL-3.0 `helme/ecg_ptbxl_benchmarking`) is excluded
  and not copied.

## Non-Clinical Notice

This software and its outputs are for research and engineering benchmarking only. It
is not a medical device and must not be used for clinical diagnosis, triage, or
patient care.
