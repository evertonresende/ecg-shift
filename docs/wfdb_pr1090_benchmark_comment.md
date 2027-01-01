Following up on `#1090` (merged as `c22b3e0`, released in `wfdb 7.1.0`), I ran a
full-scale validation of WFDB format `516` across **26,799 clinical 12-lead 500 Hz
ECGs** (`21,799` `PTB-XL 1.0.3` + `5,000` unique-subject `MIMIC-IV-ECG 1.0`; `1.608`
billion 16-bit samples), plus a **2,000-record multi-codec + cold-cache benchmark** and
edge-case regression tests.

*(Measured on `main` at `c22b3e0`, where package metadata still reported `7.0.0`,
on local NVMe; no remote reads.)*

### Key Highlights for `wfdb` Maintainers

1. **Zero failures across `26,799` full-scale roundtrips (`1.608` billion samples):**
   - **100.0% (`26,799 / 26,799`)** digital sample bit-exactness, missing-sample
     sentinel (`-32768`) mask-exactness, and compliant 2-file splitting (`_0.dat` 8
     leads + `_1.dat` 4 leads).
   - `PTB-XL` (`n = 21,799`, `1000 ADU/mV`): `2,507.33 -> 732.37 MiB` (**`3.424x`**,
     `4.70 bits/sample`, `70.79%` savings).
   - `MIMIC-IV-ECG` (`n = 5,000` unique subjects, `seed = 42`, `200 ADU/mV`):
     `575.19 -> 132.81 MiB` (**`4.331x`**, `3.71 bits/sample`, `76.91%` savings).
     Extrapolating via `5,000`-replicate bootstrap onto all `800,035` `MIMIC-IV-ECG 1.0`
     records projects **`96.51 -> 22.28 GB`** (`10^9` bytes; 95% CI
     `[22.17, 22.39] GB`, `76.91%` savings `[76.80%, 77.02%]`), assuming
     earliest-study-per-subject records are representative of repeat studies.
2. **Legacy 12-bit `wfdb 212` overflow & codec size efficiency (`n = 1,000` subset per cohort; full cohorts above):**
   - `40.9%` of `PTB-XL` (`409 / 1,000`) and `0.2%` of `MIMIC-IV-ECG` (`2 / 1,000`)
     exceed the 12-bit signed range (`[-2048, +2047]`). `wfdb.write_record(...,
     formats="212")` safely catches this by raising `ValueError` (leaving `591` and
     `998` writable at `1.33x`).
   - `wfdb 516` writes **`1,000 / 1,000` (`100.0%`)** bit-exact, mask-exact, and
     metadata-exact at **`3.40x` (`PTB-XL`) to `4.28x` (`MIMIC-IV-ECG`)**, beating
     `wfdb 16 + zstd-3` (`1.86x` / `2.84x`) by **`1.83x` and `1.51x`** in size
     efficiency.
3. **Cold-cache decode latency (`POSIX_FADV_DONTNEED`, advisory kernel hint, 1 cold pass/record):**
   - `wfdb_flac_516` median cold read is **`4.01 ms` / p99 `5.73 to 5.88 ms`**
     (`+0.35 to +0.39 ms` over warm cache).
   - End-to-end `wfdb.read_record` (`4.01 ms` cold p50) is ~`2.0 to 2.2 ms` above raw
     `soundfile` FLAC decoding (`1.84 to 1.98 ms` cold p50 across levels `0.0` to `1.0`),
     which presumably reflects WFDB `.hea` parsing, metadata handling, and two-file
     channel assembly on top of libFLAC decode (not profiled).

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
(`MIMIC-IV-ECG`) records accepted without 12-bit overflow (`ValueError`).
`wfdb_16_gzip_l6` and `wfdb_16_zstd_l3` rows time in-memory decompression of the
`.hea`+`.dat` bundle only (no `wfdb.read_record`), so their read latencies are not
comparable to the `wfdb_*` rows; `Metadata Exact` is byte-equality there. Raw
`flac_level_*` rows benchmark waveform-only `soundfile` encode/decode without a WFDB
`.hea` roundtrip (`Metadata Exact = N/A`).

### Edge-Case & Metadata-Fidelity Verification (`tests/test_mit_upgrades.py`)

- **16-channel automatic split (`8 + 8` FLAC files):** PASS (`bit_exact`, `metadata_exact`).
- **24-bit FLAC format `524` roundtrip:** PASS (`bit_exact`, `metadata_exact`).
- **Non-zero `baseline` (`125`), fractional `adc_gain` (`333.5`), and `#` comments:** PASS
  (`metadata_exact = True` across `fs`, `n_samples`, `channel_names`, `units`, `adc_gain`,
  `baseline`, `comments`).
- **Truncated / corrupt `.dat` FLAC stream:** PASS (raises explicitly on decode).

### Practical API Notes at `c22b3e0`

1. Per-channel logical metadata (`adc_gain`, `baseline`, `units`, `name`) lives under
   `record.metadata.channels[i].logical`, while storage fields (`format`, `file_name`)
   live under `record.metadata.channels[i].storage`.
2. In `MIMIC-IV-ECG 1.0`, `aVF` precedes `aVL` in **5,000 / 5,000 (100.0%)** audited
   records; explicit lead selection by normalized `channel.logical.name` remains essential.
3. Non-standard header dates in `ecg-arrhythmia 1.0.0` (dates like `24-Mar-2021`, not
   `DD/MM/YYYY`) emit per-record `UserWarning` in `wfdb/io/_header.py` during batch
   ingestion while decoding signals cleanly.

### Minimal Local Reproduction

```sh
git clone https://github.com/evertonresende/ecg-shift.git
cd ecg-shift
uv sync --locked --group dev
uv run pytest tests/test_wfdb_io.py tests/test_mit_upgrades.py -v
```

Full standalone benchmark report and tables:
[`track_b_wfdb_flac_report.md`](https://github.com/evertonresende/ecg-shift/blob/main/reports/track_b_wfdb_flac_report.md)
(in [`evertonresende/ecg-shift`](https://github.com/evertonresende/ecg-shift)).
