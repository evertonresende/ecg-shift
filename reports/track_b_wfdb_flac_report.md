# Track B Technical Validation Report: `wfdb` v7 FLAC Format `516` (`#1090`)

This standalone engineering report provides an empirical, bit-exact, and multi-codec
validation of lossless FLAC storage (WFDB format `516`, merged in `MIT-LCP/wfdb-python`
PR `#1090` on `2026-12-27`, commit `c22b3e0`, released in `wfdb 7.1.0`; package metadata
still reported `7.0.0` at `c22b3e0`) across **26,799 clinical
12-lead ECG records** from two PhysioNet repositories: all **21,799** high-resolution
`500 Hz` records of `PTB-XL 1.0.3` and a deterministic **5,000-subject** subset
(`seed = 42`, earliest study per unique `subject_id`) of `MIMIC-IV-ECG 1.0`.

> Ready-to-post maintainer summary for `MIT-LCP/wfdb-python#1090`:
> [docs/wfdb_pr1090_benchmark_comment.md](../docs/wfdb_pr1090_benchmark_comment.md).

## 1. Test Harness and Exactness Criteria

Every record was read via the modern `wfdb` v7 API (`wfdb.read_record(...,
layout="uniform")`), written back to format `516` via `wfdb.write_signals` /
`wfdb.write_record`, and re-read from local NVMe under 8 `spawn` worker processes
(`OMP_NUM_THREADS=1`). For every record we verified:

1. **Automatic 12-lead FLAC channel splitting:** FLAC streams cap at 8 channels per
   file, so 12-lead ECGs must split into two `.dat` files (`_0.dat` holding 8 leads and
   `_1.dat` holding 4 leads) referenced from a single `.hea` header.
2. **Digital sample bit-exactness (`bit_exact`):** exact equality of unmasked integer
   ADC samples (`d_signal`) between source format `16` and roundtripped format `516`.
3. **Missing-sample sentinel fidelity (`mask_exact`):** exact equality of `NaN` /
   `int16` sentinel masks (`-32768`) before and after roundtrip, critical on
   `MIMIC-IV-ECG` where clinical lead-off segments are stored as missing sentinels.
4. **Full metadata fidelity (`metadata_exact`):** verified across the 2,000-record
   multi-codec benchmark and edge-case unit tests (`fs`, `n_samples`, `channel_names`,
   `units`, `adc_gain`, `baseline`, and `#` comments).

## 2. Aggregate Bit-Exactness, Measured Bitrate, and Full-Archive Projection

| Dataset | Records | Bit-Exact | Mask-Exact | 2-File Split | Bits/Sample | Storage Savings | Overall Ratio | Median Ratio (IQR) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| PTB-XL (`1000 ADU/mV`) | 21,799 | 21,799 (100%) | 21,799 (100%) | 21,799 (100%) | 4.70 | 70.79% | 3.424x | 3.480x (3.219 to 3.729) |
| MIMIC-IV-ECG (`200 ADU/mV`) | 5,000 | 5,000 (100%) | 5,000 (100%) | 5,000 (100%) | 3.71 | 76.91% | 4.331x | 4.164x (3.925 to 4.498) |

Full summary, tail, stratified, and bootstrap projection tables:
[flac516_benchmark_summary.md](tables/flac516_benchmark_summary.md),
[track_b_flac_tails.md](tables/track_b_flac_tails.md),
[track_b_flac_stratified.md](tables/track_b_flac_stratified.md), and
[track_b_mimic_projection_ci.md](tables/track_b_mimic_projection_ci.md).

- **Zero failures across 26,799 measured records (1.608 billion 16-bit samples):** every
  single record achieved exact `bit_exact = True`, `mask_exact = True`, and 100%
  compliant 2-file FLAC splitting (`_0.dat`, `_1.dat`).
- **Measured lossless storage reduction:** uncompressed WFDB format `16` plus `.hea`
  headers consumes `16.08 bits/sample` (`2.010 bytes/sample`). Lossless FLAC `516`
  reduces this to **4.70 bits/sample** on `PTB-XL` (`2,507.33 MiB -> 732.37 MiB`) and
  **3.71 bits/sample** on the `5,000`-subject `MIMIC-IV-ECG` sample (`575.19 MiB ->
  132.81 MiB`).
- **Full PhysioNet archive projection (extrapolated from `5,000` measured subjects):**
  Projecting our measured `5,000` unique-subject `MIMIC-IV-ECG` sample (`seed = 42`,
  `5,000`-replicate bootstrap) onto the complete **800,035-record `MIMIC-IV-ECG 1.0`**
  archive yields a **projected** reduction of raw uncompressed 12-lead storage from
  **`96.51 GB`** (`10^9` bytes) down to **`22.28 GB` lossless (95% bootstrap CI `[22.17, 22.39] GB`,
  overall ratio `4.331x` `[4.310x, 4.352x]`, `76.91%` savings `[76.80%, 77.02%]`)**,
  saving approximately **74.2 GB** (`10^9` bytes) per mirror while preserving exact digital ADC integers
  and missing-sample masks. Note that this is a statistical projection assuming the
  earliest-study-per-subject sample is representative of repeat studies across the archive.

## 3. Multi-Codec Comparison and Cold-Cache (`POSIX_FADV_DONTNEED`) Latency

To benchmark `wfdb_flac_516` against alternative archival and streaming formats under
identical hardware and OS page-cache eviction (`os.posix_fadvise(...,
POSIX_FADV_DONTNEED)` advisory hint, 1 cold read per record on local NVMe), Experiment
5C evaluated eight codec configurations across `1,000` `PTB-XL` and `1,000`
`MIMIC-IV-ECG` clinical 12-lead records (`seed = 42`, 8 `spawn` workers; full table in
[track_b_codec_comparison_summary.md](tables/track_b_codec_comparison_summary.md)):

![Track B Multi-Codec and Cold-Cache Comparison](figures/track_b_codec_comparison.png)

| Dataset | Codec | Valid Written (`n / 1,000`) | Bit/Mask Exact | Metadata Exact | Overall Ratio | Bits/Sample | Write p50 (ms) | Warm Read p50 (ms) | Cold Read p50 (ms) | Cold Read p99 (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `PTB-XL` | `wfdb_16` | 1,000 | 100.0% | 100.0% | 0.9991x | 16.095 | 3.48 | 1.44 | 1.89 | 2.86 |
| `PTB-XL` | `wfdb_212` | **591** | **59.1%** | 59.1% | 1.3292x | 12.099 | 3.66 | 2.08 | 2.52 | 3.66 |
| `PTB-XL` | `wfdb_16_gzip_l6` | 1,000 | 100.0% | 100.0% | 1.8250x | 8.811 | 7.80 | 0.94 | 1.13 | 1.63 |
| `PTB-XL` | `wfdb_16_zstd_l3` | 1,000 | 100.0% | 100.0% | 1.8620x | 8.637 | 1.14 | 0.25 | 0.43 | 0.73 |
| `PTB-XL` | **`wfdb_flac_516`** | **1,000** | **100.0%** | **100.0%** | **3.4033x** | **4.725** | **16.70** | **3.62** | **4.01** | **5.88** |
| `PTB-XL` | `flac_level_0.00` | 1,000 | 100.0% | N/A | 3.3623x | 4.783 | 12.68 | 1.69 | 1.91 | 2.91 |
| `PTB-XL` | `flac_level_0.50` | 1,000 | 100.0% | N/A | 3.3153x | 4.851 | 13.17 | 1.81 | 1.98 | 3.31 |
| `PTB-XL` | `flac_level_1.00` | 1,000 | 100.0% | N/A | 3.5059x | 4.587 | 14.14 | 1.83 | 1.98 | 3.14 |
| `MIMIC-IV-ECG` | `wfdb_16` | 1,000 | 100.0% | 100.0% | 0.9991x | 16.098 | 3.54 | 1.51 | 1.88 | 2.89 |
| `MIMIC-IV-ECG` | `wfdb_212` | **998** | 99.8% | 99.8% | 1.3291x | 12.101 | 3.69 | 2.28 | 2.66 | 3.87 |
| `MIMIC-IV-ECG` | `wfdb_16_gzip_l6` | 1,000 | 100.0% | 100.0% | 2.7606x | 5.826 | 9.82 | 0.77 | 0.94 | 1.45 |
| `MIMIC-IV-ECG` | `wfdb_16_zstd_l3` | 1,000 | 100.0% | 100.0% | 2.8401x | 5.663 | 1.15 | 0.25 | 0.40 | 0.70 |
| `MIMIC-IV-ECG` | **`wfdb_flac_516`** | **1,000** | **100.0%** | **100.0%** | **4.2848x** | **3.754** | **15.04** | **3.66** | **4.01** | **5.73** |
| `MIMIC-IV-ECG` | `flac_level_0.00` | 1,000 | 100.0% | N/A | 4.2748x | 3.762 | 11.14 | 1.66 | 1.84 | 2.92 |
| `MIMIC-IV-ECG` | `flac_level_0.50` | 1,000 | 100.0% | N/A | 4.2405x | 3.793 | 11.73 | 1.79 | 1.91 | 3.08 |
| `MIMIC-IV-ECG` | `flac_level_1.00` | 1,000 | 100.0% | N/A | 4.3489x | 3.698 | 12.20 | 1.81 | 1.92 | 3.11 |

Note: `wfdb_212` ratio and latency columns summarize only the `591 / 1,000` (`PTB-XL`)
and `998 / 1,000` (`MIMIC-IV-ECG`) records whose sample amplitudes fit within 12-bit
signed range (`[-2048, +2047]`). `wfdb_16_gzip_l6` and `wfdb_16_zstd_l3` rows time
in-memory decompression of the `.hea`+`.dat` bundle only (no `wfdb.read_record`), so
their read latencies are not comparable to the `wfdb_*` rows; `Metadata Exact` reflects
byte-equality of the bundle there. Raw `flac_level_*` rows encode/decode raw 16-bit
arrays via `soundfile` without writing or reading a WFDB `.hea` file, so `Metadata
Exact` is `N/A`.

Four concrete engineering conclusions follow directly from this table:

1. **Legacy 12-bit `wfdb 212` cannot store high-gain clinical archives:** `40.9%` of
   `PTB-XL` records (`409 / 1,000` at `1000 ADU/mV`) and `0.2%` of `MIMIC-IV-ECG`
   records (`2 / 1,000` at `200 ADU/mV`) exceed the 12-bit signed range
   (`[-2048, +2047]`). `wfdb.write_record(..., formats="212")` safely catches this
   overflow by raising `ValueError` and refusing to write corrupt files, making format
   `212` unusable on `40.9%` of `PTB-XL` while yielding only `1.33x` size reduction on
   the `591` records that do fit.
2. **FLAC linear predictive coding dominates general-purpose compressors:** `wfdb_flac_516`
   produces files **`1.83x` smaller than `zstd-3`** and **`1.86x` smaller than `gzip-6`**
   on `PTB-XL` (`1.51x` and `1.55x` smaller on `MIMIC-IV-ECG`) because linear predictive
   coding exploits smooth physiological ECG autocorrelation that byte-oriented LZ77/FSE
   codecs miss.
3. **Cold-cache decoding remains sub-6 ms at p99:** Issuing the advisory OS page-cache
   eviction hint `POSIX_FADV_DONTNEED` before each single-pass read adds `+0.35 ms`
   (`MIMIC-IV-ECG`: `3.66 -> 4.01 ms`) to `+0.39 ms` (`PTB-XL`: `3.62 -> 4.01 ms`) to
   `wfdb_flac_516` median read time (cold p99 `5.73 to 5.88 ms`).
4. **End-to-end WFDB read pipeline vs. raw `soundfile` decode:** End-to-end
   `wfdb.read_record` (`4.01 ms` cold p50) takes ~`2.0 to 2.2 ms` longer than raw
   `soundfile` FLAC array decoding (`1.84 to 1.98 ms` cold p50 across compression levels
   `0.0` to `1.0`), which presumably reflects WFDB `.hea` parsing, metadata handling,
   multi-file channel assembly, and Python wrapper dispatch on top of libFLAC decode
   (not profiled). Increasing raw FLAC compression level from `0.0` to `1.0` adds `1.06 to 1.46 ms`
   write cost for `+0.07x` (`MIMIC`: `4.2748x -> 4.3489x`) to `+0.14x` (`PTB-XL`:
   `3.3623x -> 3.5059x`) extra compression ratio at nearly unchanged cold decode speed.

## 4. Signal-Processing Drivers of Lossless Compression Ratio

![Track B wfdb v7 FLAC 516 Deep Dive](figures/track_b_flac_deep_dive.png)

Three distinct mechanisms explain the empirical compression distribution across the two
hospitals:

1. **ADC quantization gain (`200` vs. `1000 ADU/mV`).**
   `MIMIC-IV-ECG` digitizes at `200 ADU/mV` (`5 uV/LSB`), whereas `PTB-XL` digitizes at
   `1000 ADU/mV` (`1 uV/LSB`). Coarser LSB steps yield ~2.3 bits lower quantization noise
   per sample, directly explaining why `MIMIC-IV-ECG` achieves `3.71 bits/sample` vs.
   `4.70 bits/sample` on `PTB-XL`.
2. **Bimodal hardware-family split inside `MIMIC-IV-ECG` (`bandwidth` metadata).**
   Stratifying `MIMIC-IV-ECG` by `machine_measurements.csv` `bandwidth` uncovers two
   sharply separated hardware regimes inside Beth Israel Deaconess Medical Center:
   - `0.005-150 Hz` (`n = 3,757`) and `0.05-150 Hz` (`n = 413`): median compression
     **4.080x** (IQR 3.874 to 4.300) and **4.135x** (IQR 3.928 to 4.364).
   - `0.0005-150 Hz` (`n = 830`, 16.6% of cohort, coinciding with `<not specified>`
     filtering, `n = 818`): median compression jumps by **+60%** to **6.537x** (IQR
     5.629 to 7.506, p95 9.169x), reflecting a lower high-frequency ADC residual floor
     before FLAC linear predictive coding (LPC).
   - Records containing constant sentinel/flatline runs compress up to `139.7x` while
     retaining 100% exact `mask_exact` roundtrip parity.
3. **Heart-rate and QRS-density scaling inside `PTB-XL`.**
   Within a fixed `1000 ADU/mV` gain, lossless FLAC ratio varies monotonically with the
   number of high-slew-rate QRS complexes per 10-second window:
   - `SB` (Sinus Bradycardia, `n = 637`): median **3.854x** (IQR 3.525 to 4.175)
   - `NSR` (`n = 16,748`): median **3.506x** (IQR 3.264 to 3.741)
   - `1AVB` / `RBBB` / `LBBB` / `AF`: median **3.335x to 3.390x**
   - `STach` (Sinus Tachycardia, `n = 826`): median **3.110x** (IQR 2.914 to 3.281)
   Longer quiescent TP intervals in bradycardia reduce LPC prediction residuals, giving
   a **24% higher** compression ratio on `SB` than `STach`.

## 5. Full-Scale 26,799-Record Encode/Decode Tail Latency and Edge-Case Suite

| Dataset | Write p50 (ms) | Write p95 (ms) | Write p99 (ms) | Read p50 (ms) | Read p95 (ms) | Read p99 (ms) | Read Max (ms) | Wall-Clock (8 workers) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| PTB-XL (`n = 21,799`) | 21.33 | 26.54 | 29.32 | 3.30 | 4.15 | 5.41 | 10.60 | 81.94 s (266.0 rec/s) |
| MIMIC-IV-ECG (`n = 5,000`) | 21.79 | 29.14 | 33.03 | 3.54 | 5.57 | 7.42 | 12.80 | 22.51 s (222.1 rec/s) |

Across all 26,799 records, decode tail latency stays tightly bounded (`p99 = 5.41 to
7.42 ms`, `max = 10.60 to 12.80 ms`, delivering **269 to 297 records/s per worker** or
**> 30 MiB/s source-equivalent per worker**). Complementary automated edge-case tests in
[tests/test_mit_upgrades.py](../tests/test_mit_upgrades.py) additionally verify:

- **16-channel automatic multi-file split (`8 + 8` FLAC files):** bit-exact and
  metadata-exact.
- **24-bit FLAC format `524` roundtrip:** bit-exact and metadata-exact.
- **Non-zero `baseline` (`125`), fractional `adc_gain` (`333.5`), and `#` comments:**
  100% metadata-exact.
- **Truncated / corrupt FLAC `.dat` stream:** raises explicitly on read rather than
  returning corrupted samples.

## 6. Practical `wfdb` v7 API Notes Observed at `c22b3e0`

1. **Channel metadata layout (`wfdb` v7 at `c22b3e0`, released in `7.1.0`):** per-channel `adc_gain`, `baseline`, and
   `units` reside on `record.metadata.channels[i].logical`, while `format` and
   `file_name` reside on `record.metadata.channels[i].storage`.
2. **Non-standard header dates:** `ecg-arrhythmia 1.0.0` records carry dates like
   `24-Mar-2021` (not `DD/MM/YYYY`), which trigger `UserWarning` in `wfdb/io/_header.py` while
   parsing signals cleanly; callers batch-processing tens of thousands of records should
   be aware of log volume.
3. **Explicit lead selection by `sig_name`:** `MIMIC-IV-ECG` stores `aVF` before `aVL`
   in **5,000 / 5,000 (100.0%)** audited records
   ([track_b_mimic_projection_ci.md](tables/track_b_mimic_projection_ci.md)), and `PTB-XL`
   uses uppercase `AVR`/`AVL`/`AVF`. Canonical channel selection by normalized `sig_name`
   remains mandatory before modeling.
