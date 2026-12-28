# AGENTS.md

`ecg-shift` is a research and engineering benchmark for cross-hospital 12-lead ECG
distribution shift, label-budgeted domain adaptation, and `wfdb` v7 FLAC (`#1090`)
storage validation.

## Layout

- `src/ecg_shift/`: library code (`data`, `cohort`, `models`, `training`, `evaluation`, `constants.py`)
- `configs/`: experiment configs and frozen evaluation protocols
- `scripts/`: CLI entry points for data prep, audits, and benchmarks
- `notebooks/`: Colab execution notebooks
- `tests/`: pytest suite
- `reports/`: generated tables (`reports/tables/`) and figures (`reports/figures/`)

## Commands

Run commands from the repository root with `uv`:

```sh
uv run pytest
uv run ruff check .
uv run ruff format .
```

Keep local VPS environments light (`uv sync --group dev`). Install the `ml` extra
(`torch`, `peft`, `safetensors`, `huggingface-hub`) only on GPU machines such as
Google Colab T4 or H100.

## Methodological Rules

1. Never touch the locked `G12EC` test or adaptation pool for hyperparameter tuning,
   early stopping, or calibration choices. Run all development tuning on
   `Chapman-Shaoxing` (`JS00001..JS10646`, all 6 primary classes valid), keep
   `Ningbo` (`JS10647..JS45551`, where `AF` has 0 labels and `AFL` has 7,615)
   as a separate label-policy shift diagnostic cohort with `AF` masked (`None`),
   and freeze `PROTOCOL.md` and `configs/frozen_g12ec.yaml` before evaluating
   `G12EC` once.
2. Keep strict label accounting in few-shot regimes. Every target label read during
   training, validation, calibration, or threshold selection counts inside the
   reported budget `N`. In `PTB-XL`, parse rhythm SCP codes by key presence
   (never filter `likelihood > 0`, as rhythm labels use `likelihood = 0.0`).
3. Always select ECG leads by channel name (`sig_name`), never by numeric index, and
   assert physical units (`mV`). Canonical 12-lead order is
   `["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]`.
   The 8 independent leads for `ECG-JEPA` and `xresnet1d101` are
   `["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]`.
4. Never copy GPL-3.0 code (such as `helme/ecg_ptbxl_benchmarking`). Keep all
   implementations MIT or Apache-2.0 clean-room.
5. Never train published Hugging Face weights on `MIMIC-IV-ECG` (ODbL v1.0). Use the
   5,000-subject `MIMIC-IV-ECG` subset strictly for the `wfdb` v7 FLAC `#1090`
   bit-exact roundtrip benchmark, Welch PSD, site probe, and `wfdb.processing.xqrs`
   heart rate check against `rr_interval`.
6. Never store tens of thousands of loose files on Google Drive FUSE in Colab. Stage
   loose files on local `/content/` NVMe and persist packed shards and manifests only.
7. This repository is a research and engineering benchmark only. It is not a medical
   device and is not for clinical use.
