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

## Key Empirical Results Completed (Phases 0, 1, and Track B)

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
