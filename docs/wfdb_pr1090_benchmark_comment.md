Following up on `#1090` (merged in `wfdb 7.0.0`, commit `c22b3e0`), I ran a full-scale
clinical validation of WFDB format `516` across **26,799 clinical 12-lead 500 Hz ECGs**
(`21,799` `PTB-XL 1.0.3` + `5,000` unique-subject `MIMIC-IV-ECG 1.0`, `1.608` billion
16-bit samples), together with a **2,000-record multi-codec + cold-cache benchmark**
(`wfdb 16`, `wfdb 212`, `gzip-6`, `zstd-3`, `wfdb 516`, and raw `soundfile` FLAC levels
`0.0/0.5/1.0`) and edge-case regression tests.

*(Measured on `wfdb 7.0.0` `c22b3e0` on local NVMe, prior to the `7.2.x` remote HTTP/S3
FLAC reading updates in `#1102` / `#1120`.)*

### Key Highlights for `wfdb` Maintainers

1. **Why format `516` matters over legacy 12-bit `wfdb 212` (`40.9%` `PTB-XL` overflow):**
   Across `1,000` `PTB-XL` records (`1000 ADU/mV`), `40.9%` (`409 / 1,000`) exceed the
   12-bit signed amplitude range (`[-2048, +2047]`). `wfdb.write_record(...,
   formats="212")` safely catches these overflows by raising `ValueError` and refusing
   to write corrupt files (leaving `591 / 1,000` writable on `PTB-XL` and `998 / 1,000`
   on `MIMIC-IV-ECG` at `200 ADU/mV`, with `1.33x` ratio on the writable subset). By
   contrast, `wfdb 516` writes **`1,000 / 1,000` (`100.0%`)** bit-exact, mask-exact,
   and metadata-exact at **`3.40x` (`PTB-XL`) to `4.28x` (`MIMIC-IV-ECG`)**, beating
   `wfdb 16 + zstd-3` (`1.86x` / `2.84x`) by **`1.83x` (`PTB-XL`) and `1.51x`
   (`MIMIC-IV-ECG`)** in storage efficiency.
2. **Cold-cache decode latency (`POSIX_FADV_DONTNEED`) and end-to-end WFDB read cost:**
   Issuing the advisory OS page-cache eviction hint `os.posix_fadvise(...,
   POSIX_FADV_DONTNEED)` before each single-pass read on local NVMe gives
   `wfdb_flac_516` median cold read latency of **p50 `4.01 ms` / p99 `5.73 to 5.88 ms`**
   (`+0.35 ms` on `MIMIC-IV-ECG` `3.66 -> 4.01 ms`; `+0.39 ms` on `PTB-XL`
   `3.62 -> 4.01 ms`; note `posix_fadvise` is an advisory kernel hint measured with 1
   cold pass per record). End-to-end `wfdb.read_record` (`4.01 ms` cold p50) takes
   ~`2.0 ms` more than raw `soundfile` FLAC array decoding of the same waveforms
   (`1.84 to 1.98 ms` cold p50 across compression levels `0.0` to `1.0`), reflecting
   the combined cost of WFDB `.hea` parsing, metadata object construction, two-file
   channel assembly, and Python dispatch rather than libFLAC decode alone. Raising raw
   FLAC compression level from `0.0` to `1.0` adds `1.06 to 1.46 ms` write time for
   `+0.07x` (`MIMIC`) to `+0.14x` (`PTB-XL`) extra ratio at nearly unchanged cold
   decode latency.
3. **Zero failures across `26,799` full-scale roundtrips (`1.608` billion samples):**
   - **100.0% (`26,799 / 26,799`)** digital sample bit-exactness, missing-sample
     sentinel (`-32768`) mask-exactness, and compliant 2-file splitting (`_0.dat` 8
     leads + `_1.dat` 4 leads).
   - **Measured lossless storage reduction:** `PTB-XL` (`n = 21,799`, `1000 ADU/mV`)
     shrinks `2,507.33 MiB -> 732.37 MiB` (**`3.424x`**, `4.70 bits/sample`, `70.79%`
     savings); `MIMIC-IV-ECG` (`n = 5,000` unique subjects, `seed = 42`, `200 ADU/mV`)
     shrinks `575.19 MiB -> 132.81 MiB` (**`4.331x`**, `3.71 bits/sample`, `76.91%`
     savings).
   - **Archive projection (extrapolated from `5,000` measured subjects):** Projecting
     the `5,000` earliest-study-per-subject records (`5,000`-replicate bootstrap) onto
     the full `800,035`-record `MIMIC-IV-ECG 1.0` archive yields a **projected**
     reduction from `96.51 GB` uncompressed to **`22.28 GB` lossless (95% bootstrap CI
     `[22.17, 22.39] GB`, `76.91%` savings `[76.80%, 77.02%]`)**, assuming the
     earliest-study-per-subject sample is representative of repeat studies across the
     archive.

### Multi-Codec & Cold-Cache Comparison (`n = 1,000` `PTB-XL` + `n = 1,000` `MIMIC-IV-ECG`)

| Dataset | Codec | Valid Written (`n / 1,000`) | Bit/Mask Exact | Metadata Exact | Overall Ratio | Bits/Sample | Write p50 (ms) | Warm Read p50 (ms) | Cold Read p50 (ms) | Cold Read p99 (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `PTB-XL` | `wfdb_16` | 1,000 | 100.0% | 100.0% | 0.999x | 16.10 | 3.48 | 1.44 | 1.89 | 2.86 |
| `PTB-XL` | `wfdb_212` | **591** | **59.1%** | 59.1% | 1.329x | 12.10 | 3.66 | 2.08 | 2.52 | 3.66 |
| `PTB-XL` | `wfdb_16_gzip_l6` | 1,000 | 100.0% | 100.0% | 1.825x | 8.81 | 7.80 | 0.94 | 1.13 | 1.63 |
| `PTB-XL` | `wfdb_16_zstd_l3` | 1,000 | 100.0% | 100.0% | 1.862x | 8.64 | 1.14 | 0.25 | 0.43 | 0.73 |
| `PTB-XL` | **`wfdb_flac_516`** | **1,000** | **100.0%** | **100.0%** | **3.403x** | **4.73** | **16.70** | **3.62** | **4.01** | **5.88** |
| `PTB-XL` | `flac_level_1.00` | 1,000 | 100.0% | N/A | 3.506x | 4.59 | 14.14 | 1.83 | 1.98 | 3.14 |
| `MIMIC-IV-ECG` | `wfdb_16` | 1,000 | 100.0% | 100.0% | 0.999x | 16.10 | 3.54 | 1.51 | 1.88 | 2.89 |
| `MIMIC-IV-ECG` | `wfdb_212` | **998** | 99.8% | 99.8% | 1.329x | 12.10 | 3.69 | 2.28 | 2.66 | 3.87 |
| `MIMIC-IV-ECG` | `wfdb_16_gzip_l6` | 1,000 | 100.0% | 100.0% | 2.761x | 5.83 | 9.82 | 0.77 | 0.94 | 1.45 |
| `MIMIC-IV-ECG` | `wfdb_16_zstd_l3` | 1,000 | 100.0% | 100.0% | 2.840x | 5.66 | 1.15 | 0.25 | 0.40 | 0.70 |
| `MIMIC-IV-ECG` | **`wfdb_flac_516`** | **1,000** | **100.0%** | **100.0%** | **4.285x** | **3.75** | **15.04** | **3.66** | **4.01** | **5.73** |
| `MIMIC-IV-ECG` | `flac_level_1.00` | 1,000 | 100.0% | N/A | 4.349x | 3.70 | 12.20 | 1.81 | 1.92 | 3.11 |

Notes: `wfdb_212` ratio and latency reflect only the `591` (`PTB-XL`) and `998`
(`MIMIC-IV-ECG`) records accepted without 12-bit overflow (`ValueError`). Raw
`flac_level_*` rows benchmark waveform-only `soundfile` encode/decode without a WFDB
`.hea` roundtrip (`Metadata Exact = N/A`).

### Edge-Case & Metadata-Fidelity Verification (`tests/test_mit_upgrades.py`)

- **16-channel automatic split (`8 + 8` FLAC files):** PASS (`bit_exact`, `metadata_exact`).
- **24-bit FLAC format `524` roundtrip:** PASS (`bit_exact`, `metadata_exact`).
- **Non-zero `baseline` (`125`), fractional `adc_gain` (`333.5`), and `#` comments:** PASS
  (`metadata_exact = True` across `fs`, `n_samples`, `channel_names`, `units`, `adc_gain`,
  `baseline`, `comments`).
- **Truncated / corrupt `.dat` FLAC stream:** PASS (raises explicitly on decode).

### Practical `wfdb 7.0.0` API Notes Observed at Scale

1. Per-channel logical metadata (`adc_gain`, `baseline`, `units`, `name`) lives under
   `record.metadata.channels[i].logical`, while storage fields (`format`, `file_name`)
   live under `record.metadata.channels[i].storage`.
2. In `MIMIC-IV-ECG 1.0`, `aVF` precedes `aVL` in **5,000 / 5,000 (100.0%)** audited
   records; explicit lead selection by normalized `channel.logical.name` remains essential.
3. Non-standard header dates in `ecg-arrhythmia 1.0.0` (e.g., `24-Mar-2021 06:33:19`)
   emit per-record `UserWarning` in `wfdb/io/_header.py` during batch ingestion while
   decoding signals cleanly.

### Minimal Local Reproduction (in [`evertonresende/ecg-shift`](https://github.com/evertonresende/ecg-shift))

```sh
git clone https://github.com/evertonresende/ecg-shift.git
cd ecg-shift
uv sync --locked --group dev
uv run pytest tests/test_wfdb_io.py tests/test_mit_upgrades.py -v
```

Full standalone report, tables, and figure (archived at Zenodo DOI [`10.5281/zenodo.25852878`](https://doi.org/10.5281/zenodo.25852878)):

- Report: [`reports/track_b_wfdb_flac_report.md`](https://github.com/evertonresende/ecg-shift/blob/main/reports/track_b_wfdb_flac_report.md)
- Tables: [`flac516_benchmark_summary.md`](https://github.com/evertonresende/ecg-shift/blob/main/reports/tables/flac516_benchmark_summary.md) · [`track_b_flac_tails.md`](https://github.com/evertonresende/ecg-shift/blob/main/reports/tables/track_b_flac_tails.md) · [`track_b_mimic_projection_ci.md`](https://github.com/evertonresende/ecg-shift/blob/main/reports/tables/track_b_mimic_projection_ci.md) · [`track_b_codec_comparison_summary.md`](https://github.com/evertonresende/ecg-shift/blob/main/reports/tables/track_b_codec_comparison_summary.md)
- Figure: [`reports/figures/track_b_codec_comparison.png`](https://github.com/evertonresende/ecg-shift/blob/main/reports/figures/track_b_codec_comparison.png)
