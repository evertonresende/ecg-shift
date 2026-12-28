# ecg-shift

Benchmark code for cross-hospital 12-lead ECG distribution shift and `wfdb` v7 FLAC
signal storage.

## Scope

The repository covers two tracks:

- **Track A (Cross-hospital ECG shift and label-budgeted adaptation):** Separates
  label-policy shift from signal shift and measures adaptation under strict target
  label budgets across `PTB-XL` (source), `Chapman-Shaoxing` (primary development,
  with `Ningbo` kept separate as a label-policy shift diagnostic cohort), and
  `G12EC` (locked final test).
- **Track B (`wfdb` v7 FLAC `#1090` validation and throughput):** Tests bit-exact
  roundtrips, compression ratio, and I/O throughput of `wfdb` format `516` across
  `PTB-XL` (21,799 records) and a 5,000-subject `MIMIC-IV-ECG` subset.

## Repository Layout

- `src/ecg_shift/`: core package (`constants.py`, `data/`, `cohort/`, `models/`, `training/`, `evaluation/`)
- `configs/`: YAML experiment configs and frozen evaluation protocols
- `scripts/`: standalone data, audit, and benchmark scripts
- `notebooks/`: Colab GPU execution notebooks
- `tests/`: pytest suite
- `reports/`: generated tables and figures (`reports/tables/`, `reports/figures/`)
- `PLAN.md`: internal project plan (in Portuguese)

## Setup

Local CPU environment (no PyTorch or CUDA):

```sh
uv sync --group dev
```

Google Colab GPU environment (T4 or H100; preserves Colab's preinstalled CUDA
PyTorch stack and stages checkpoints on local `/content/` NVMe):

```sh
bash scripts/colab_bootstrap.sh
```

Optional remote PhysioNet download helpers:

```sh
uv sync --extra cloud --group dev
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
  CC BY 4.0; `MIMIC-IV-ECG` is ODbL v1.0 and is restricted here to storage
  benchmarks and diagnostic checks (never used to train published model weights).
- Pretrained `ECG-JEPA` backbone attribution: upstream repository
  `sehunfromdaegu/ECG_JEPA` (commit `d937ad2c`, MIT License), paper
  `arXiv:2410.08559v5` (CC BY 4.0), and released checkpoint
  `multiblock_epoch100.pth` (`341,551,405` bytes, SHA-256
  `61334869f905a7d6de32bc573c60024eaf6efba7c35c0e45fc2ea7d52b6ff66e`), pretrained
  strictly on CC BY 4.0 data (`ecg-arrhythmia 1.0.0` and `CODE-15%`). The Google
  Drive download carries no separate license file beyond the upstream MIT repo;
  published downstream weights and adapters must preserve MIT and CC BY 4.0
  attribution. Upstream `ptbxl_utils.py` (derived from GPL-3.0
  `helme/ecg_ptbxl_benchmarking`) is excluded and not copied.

## Non-Clinical Notice

This software and its outputs are for research and engineering benchmarking only. It
is not a medical device and must not be used for clinical diagnosis, triage, or
patient care.
