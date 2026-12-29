# Technical Validation Comment Ready for `MIT-LCP/wfdb-python#1090`

> Independent large-scale empirical validation of `wfdb` v7 FLAC format `516`
> (`MIT-LCP/wfdb-python#1090`, commit `c22b3e0`, `wfdb 7.0.0`) across **26,799**
> clinical 12-lead ECGs (`PTB-XL 1.0.3` + `MIMIC-IV-ECG 1.0`), plus multi-codec
> comparison (`212`, `gzip`, `zstd`, FLAC levels), cold-cache I/O, and edge-case
> roundtrip checks.

---

### Summary of Findings

We benchmarked `wfdb` v7 format `516` (`wfdb.read_record(..., layout="uniform", kind="digital")`
-> `wfdb.write_record(..., formats="516")` -> reload) across **26,799 clinical 12-lead
500 Hz ECGs (1.608 billion 16-bit samples)** on local NVMe:

- **100.0% bit-exact & mask-exact (`26,799 / 26,799`):** Zero digital ADC sample
  mismatches and zero missing-sample sentinel (`-32768`) mask mismatches across all
  `21,799` `PTB-XL` records and `5,000` unique-subject `MIMIC-IV-ECG` records (`seed=42`).
- **100.0% compliant 2-file 12-lead FLAC splitting (`_0.dat` 8 leads + `_1.dat` 4 leads)**
  and **100% metadata fidelity** (`fs`, `channel_names`, `units`, `adc_gain`, `baseline`,
  `comments`).
- **Lossless storage reduction:**
  - `PTB-XL` (`1000 ADU/mV`, `n = 21,799`): **3.424x** (`4.70 bits/sample`, 70.79% savings,
    `2,507.3 -> 732.4 MiB`, `p99 read = 5.41 ms`).
  - `MIMIC-IV-ECG` (`200 ADU/mV`, `n = 5,000`): **4.331x** (`3.71 bits/sample`, 76.91%
    savings, `575.2 -> 132.8 MiB`, `p99 read = 7.42 ms`).
  - **Full `MIMIC-IV-ECG` archive projection (`800,035` records):** shrinks raw uncompressed
    storage from `~96.5 GB` to `~22.3 GB` lossless (exact 95% bootstrap CI populated in
    `reports/tables/track_b_mimic_projection_ci.md`).
- **Signal-processing mechanisms observed:**
  - Coarser ADC quantization (`200` vs `1000 ADU/mV`) accounts for ~1.0 bit/sample higher
    compressibility on `MIMIC-IV-ECG`.
  - Stratifying `MIMIC-IV-ECG` by `bandwidth` reveals a **+60% bimodal hardware split**:
    `0.0005-150 Hz` (`n = 830`) compresses at median **6.537x** vs **4.080x** for
    `0.005-150 Hz` (`n = 3,757`).
  - Within `PTB-XL` (`1000 ADU/mV`), compression scales monotonically with QRS density:
    `SB` (`3.854x`) -> `NSR` (`3.506x`) -> `STach` (`3.110x`).
- **Edge-case verification (`tests/test_mit_upgrades.py`):**
  - 16-channel multi-file split (`8 + 8` FLAC files): **PASS** (`bit_exact`, `metadata_exact`).
  - 24-bit FLAC format `524` roundtrip: **PASS** (`bit_exact`, `metadata_exact`).
  - Non-zero `baseline` (`125`), fractional `adc_gain` (`333.5`), and clinical `#` comments:
    **PASS** (`metadata_exact = True`).
  - Truncated / corrupt `.dat` FLAC stream: **PASS** (fails explicitly on read).
  - Direct multi-codec benchmark (`wfdb 16`, `wfdb 212`, `gzip`, `zstd`, `wfdb 516`,
    FLAC levels `0.0/0.5/1.0`, warm vs `POSIX_FADV_DONTNEED` cold-cache read latency):
    see `reports/tables/track_b_codec_comparison_summary.md` and
    `reports/figures/track_b_codec_comparison.png`.

### Practical API Notes for `wfdb` v7 Callers

1. Per-channel logical metadata (`adc_gain`, `baseline`, `units`, `name`) lives under
   `record.metadata.channels[i].logical`, while storage fields (`format`, `file_name`)
   live under `record.metadata.channels[i].storage`.
2. In `MIMIC-IV-ECG`, `aVF` precedes `aVL` in **5,000 / 5,000 (100.0%)** audited records;
   canonical selection by `channel.logical.name` remains mandatory before modeling.
3. Non-standard header dates in `ecg-arrhythmia 1.0.0` (e.g., `24-Mar-2021 06:33:19`)
   emit `UserWarning` in `wfdb/io/_header.py` during batch ingestion while decoding cleanly.

### Minimal Reproduction

```sh
git clone https://github.com/evertonresende/ecg-shift.git
cd ecg-shift
uv sync --group dev
uv run pytest tests/test_wfdb_io.py tests/test_mit_upgrades.py -v
```

Full report and tables: `reports/track_b_wfdb_flac_report.md`,
`reports/tables/flac516_benchmark_summary.md`, `reports/tables/track_b_flac_tails.md`,
`reports/tables/track_b_mimic_projection_ci.md`, and
`reports/tables/track_b_codec_comparison_summary.md`.
