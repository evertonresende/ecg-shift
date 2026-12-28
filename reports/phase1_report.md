# Phase 1 and Track B Report: Cohorts, Storage, Signal QA, and Shift Diagnostics

This report records the empirical results from Phase 1 and Track B of `ecg-shift`,
executed on Google Colab `CPU_HIGHMEM` (8 vCPU, 52 GB RAM, local `/content/` NVMe
staging) with `wfdb 7.0.0` (commit `c22b3e0`, FLAC format `516`, PR `#1090`),
`tableone 0.9.6`, and `scripts/run_phase1_colab.py`.

## 1. Cohort Inventory and Upstream Data Integrity Findings

We audited **82,293 clinical 12-lead ECG records** across five hospital datasets,
keeping `G12EC` strictly locked to header inventory and technical spectral diagnostics
(no model tuning or label-threshold decisions) and restricting `MIMIC-IV-ECG` strictly
to Track B storage validation and non-training diagnostics.

| Cohort | Role | Records | Unique Patients |
| :--- | :--- | ---: | ---: |
| PTB-XL (all, folds 1 to 10) | Source | 21,799 | 18,869 |
| PTB-XL (train, folds 1 to 8) | Source train | 17,418 | 15,023 |
| PTB-XL (val, fold 9) | Source val | 2,183 | 1,942 |
| PTB-XL (test, fold 10) | Source internal test | 2,198 | 1,904 |
| Chapman-Shaoxing (`JS00001..JS10646`) | Dev target | 10,246 | 10,246 |
| Ningbo (`JS10647..JS45551`) | Label-policy diagnostic | 34,904 | 34,904 |
| G12EC (`challenge-2021 1.0.3`) | Locked external test | 10,344 | 10,344 |
| MIMIC-IV-ECG (`seed=42`, 1/subject) | Storage & HR diagnostic | 5,000 | 5,000 |

Full table: [cohort_inventory.md](tables/cohort_inventory.md) and
[cohort_inventory.csv](tables/cohort_inventory.csv).

Two concrete upstream PhysioNet data issues were uncovered and handled explicitly:

1. **Off-by-one boundary error in PhysioNet G12EC `RECORDS` files.**
   In `challenge-2021/1.0.3/training/georgia/`, every `g{k}/RECORDS` index file lists
   1,000 stems shifted by one at group boundaries (for example, `g1/RECORDS` lists
   `E01000`, which returns HTTP 404 under `g1/` because `E01000.hea` actually lives in
   `g2/`). Parsing the authoritative directory indexes `g1/` through `g11/` recovers
   all **10,344/10,344** `.hea` files (`g1`: 999, `g2..g10`: 1,000 each, `g11`: 345)
   with zero parse errors.
2. **Two malformed WFDB headers in PhysioNet `ecg-arrhythmia 1.0.0`.**
   Out of 45,152 `.hea` files, exactly 2 contain corrupted first lines where the
   newline separating the record header from Lead I is missing upstream:
   - `WFDBRecords/01/019/JS01052.hea` (Chapman-Shaoxing): `JS01052 12 500 500000/mV ...`
   - `WFDBRecords/23/236/JS23074.hea` (Ningbo): `S23074 12 500 5000 JS23074.mat ...`
   Both files are excluded explicitly and logged in
   [corrupt_headers_excluded.md](tables/corrupt_headers_excluded.md).

## 2. Table 1 by Site and Label-Policy Shift Evidence

The full multi-site Table 1 with pairwise Standardized Mean Differences (`smd=True`,
`pval=False`) is saved in [table1_cohorts.md](tables/table1_cohorts.md) and
[table1_cohorts.csv](tables/table1_cohorts.csv). Key cohort differences:

- **Demographics are well aligned across adults, with a pediatric tail in Ningbo.**
  Median age is 62.0 years in PTB-XL (IQR 50.0 to 72.0), Chapman-Shaoxing (50.0 to
  72.0), and G12EC (51.0 to 72.0), and 61.0 years in Ningbo (47.0 to 72.0). Age is
  missing in 132 records total (55 in Ningbo, 77 in G12EC, 0 in PTB-XL and
  Chapman-Shaoxing). PTB-XL top-codes 293 records (1.3%) at age >= 90 (raw `300`).
  Pediatric records (`age < 18`) account for 0.61% of PTB-XL (133), 1.40% of
  Chapman-Shaoxing (143), 5.60% of Ningbo (1,954, minimum age 0), and 0.03% of G12EC
  (3). Because `sex = Unknown` appears only in Ningbo (`n = 22`, 0.1%), `tableone`
  reports `nan` for the three pairwise sex SMDs among PTB-XL, Chapman-Shaoxing, and
  G12EC where the `Unknown` level has zero count in both sites.
- **Confirmed `AF` collapse into `AFL` on Ningbo.**
  On Chapman-Shaoxing, `AF` is 17.4% (1,780) and `AFL` is 4.3% (445), giving a
  composite `af_or_afl` prevalence of **21.72%** (2,225/10,246). On Ningbo, raw `AF`
  (`164889003`) is 0 and is explicitly rendered as `Masked` in Table 1, while `AFL`
  (`164890007`) is **21.82%** (7,615/34,904), matching Chapman-Shaoxing's composite
  `af_or_afl` rate within 0.10 percentage points. For comparison, `af_or_afl` is
  7.20% (1,570/21,799) in PTB-XL and 7.16% (741/10,344) in G12EC.
- **Extreme prevalence shift in `SB`, `STach`, and `NSR`.**
  `SB` jumps from 2.9% (637) in PTB-XL to 38.0% (3,889; SMD 0.965) in Chapman-Shaoxing,
  36.3% (12,670; SMD 0.926) in Ningbo, and 16.2% (1,677; SMD 0.464) in G12EC.
  `NSR` drops from 76.8% in PTB-XL to 17.8% in Chapman-Shaoxing (SMD 1.465), 18.0% in
  Ningbo (SMD 1.456), and 16.9% in G12EC (SMD 1.500).
- **Incomplete bundle branch block (`IRBBB`/`ILBBB`) and rhythm-label coverage.**
  Keeping `IRBBB` (`713426002`) separate from complete `RBBB` avoids large cross-site
  label-definition noise: `irbbb` is 5.1% in PTB-XL and 3.9% in G12EC, but 0.0% in
  Chapman-Shaoxing and 0.7% in Ningbo. In addition, `has_rhythm_label` is 96.5% in
  PTB-XL, 100.0% in Chapman-Shaoxing, and 99.8% in Ningbo, but only **56.1%**
  (5,801/10,344) in G12EC, indicating that 43.9% of G12EC records carry morphological
  or non-target diagnoses without an explicit primary/descriptive rhythm SNOMED code.

## 3. Track B: `wfdb` v7 FLAC Format `516` (`#1090`) Storage Validation

We ran a full bit-exactness, mask-exactness, compression, and throughput benchmark of
`wfdb` v7 FLAC format `516` across all **21,799 PTB-XL** records (`500 Hz`, 12 leads,
`adc_gain = 1000 ADU/mV`) and all **5,000 MIMIC-IV-ECG** unique-subject records
(`500 Hz`, 12 leads, `adc_gain = 200 ADU/mV`) using 8 `spawn` worker processes on
local NVMe.

| Dataset | Records | Bit-Exact | Mask-Exact | Source (MiB) | FLAC 516 (MiB) | Overall Ratio | Median Ratio (IQR) | Median Write (ms) | Median Read (ms) | Wall-Clock (8 workers) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| PTB-XL | 21,799 | 21,799 (100%) | 21,799 (100%) | 2,507.33 | 732.37 | 3.424x | 3.480x (3.219 to 3.729) | 21.33 | 3.30 | 81.94 s (266.0 rec/s) |
| MIMIC-IV-ECG | 5,000 | 5,000 (100%) | 5,000 (100%) | 575.19 | 132.81 | 4.331x | 4.164x (3.925 to 4.498) | 21.79 | 3.54 | 22.51 s (222.1 rec/s) |

Full table: [flac516_benchmark_summary.md](tables/flac516_benchmark_summary.md).

![Track B wfdb v7 FLAC 516 Benchmark](figures/flac516_benchmark.png)

Key Track B findings:

- **Zero lossless failures across 26,799 clinical ECGs.** Every record achieved exact
  digital sample equality (`bit_exact = True`) and exact missing-sample mask equality
  (`mask_exact = True`, including MIMIC records with `int16` sentinel values).
- **ADC quantization drives the cross-hospital compression gap.** MIMIC-IV-ECG
  compresses 26.5% better than PTB-XL (4.331x vs. 3.424x overall; 5th to 95th
  percentile 3.611x to 7.266x on MIMIC vs. 2.803x to 4.099x on PTB-XL) because MIMIC's
  coarser `200 ADU/mV` ADC gain yields lower digital residual entropy than PTB-XL's
  `1000 ADU/mV`.
- **Fast read throughput suitable for ML data loading.** Under 8-worker pool load,
  median per-record decode time is 3.30 to 3.54 ms (269 to 297 records/s per worker,
  over 30 MiB/s source-equivalent per worker), while encoding takes ~21.5 ms/record.

## 4. Packed 250 Hz 8-Lead Shards and Signal Quality Audit

We resampled all non-locked training/development/diagnostic cohorts to canonical 250 Hz
(`scipy.signal.resample_poly(..., padtype="line")`), selected the 8 independent leads
(`I, II, V1, V2, V3, V4, V5, V6`) strictly by `sig_name` in physical `mV`, enforced
per-lead signal QA (finite samples and non-flat `std > 1e-6 mV` on all 8 leads), and
wrote compressed `float16` `.npz` shards (2,048 records/shard, atomic writes, SHA-256
logged in the shard catalog).

| Cohort | Input Records | QA-Valid | Excluded | Valid (%) | Shards | Total Size (MiB) | Top QA Exclusion |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| PTB-XL | 21,799 | 21,798 | 1 | 100.00% | 11 | 709.28 | `flat_or_zero:V5` (1) |
| Chapman-Shaoxing | 10,246 | 10,231 | 15 | 99.85% | 5 | 357.81 | `flat_or_zero:V6` (8) |
| Ningbo | 34,904 | 33,328 | 1,576 | 95.48% | 17 | 1,165.02 | `flat_or_zero:V1..V6` (965) |

Full table: [signal_qa_and_shards_summary.md](tables/signal_qa_and_shards_summary.md).

**Critical QA finding on Ningbo (`1,576` excluded records, 4.52%).**
Inspecting the excluded Ningbo records reveals a strong clinical acquisition pattern
rather than random noise:

- `965` records have all six precordial leads (`V1, V2, V3, V4, V5, V6`) identically
  flat/zero, `198` have `V2, V4, V6` flat/zero, `92` have `V6` flat/zero, `68` have
  `V4, V5, V6` flat/zero, and `71` have non-finite values on `V5` or `V6`.
- Across all `1,576` excluded Ningbo records, median age is **12.0 years** (IQR 5.0 to
  48.0), **56.5%** are pediatric (`age < 18`), and `STach` prevalence is **44.7%**
  (rising to **61.2%** pediatric and **57.4%** `STach` among the 965 all-precordial-flat
  records). Among the `33,328` QA-valid Ningbo records, median age is **62.0 years**
  (IQR 49.0 to 73.0), only 3.2% are `< 18`, and `STach` is 15.0%, closely matching
  Chapman-Shaoxing (median age 62.0, `STach` 15.3%).
- This indicates that pediatric ECGs at Ningbo were frequently captured with limb leads
  only and stored inside 12-lead WFDB containers with zeroed precordial channels, while
  normal pediatric heart rates (> 100 bpm) triggered adult `STach` rules. Filtering
  these records prevents feeding zeroed chest leads into 8-lead models.

## 5. Cross-Site Spectral Shift (Welch PSD)

We computed 12-lead Welch PSDs at native 500 Hz across **2,293 QA-clean ECGs** (500 each
from PTB-XL and Chapman-Shaoxing, 499 from Ningbo, 494 from MIMIC-IV-ECG, and 300 from
G12EC). Full table: [welch_psd_summary.md](tables/welch_psd_summary.md).

![Cross-Hospital 12-Lead ECG Spectral Comparison](figures/welch_psd_by_site.png)

Key spectral findings:

- **Mains frequency separates continents cleanly.**
  Chinese cohorts exhibit strong 50 Hz mains interference (`ratio_50hz > 3` in 23.60% of
  Chapman-Shaoxing and 18.84% of Ningbo vs. 8.80% and 5.61% at 60 Hz), plus 100 Hz and
  150 Hz harmonics. US G12EC exhibits strong 60 Hz mains peaks (`ratio_60hz > 3` in
  27.67% vs. 16.33% at 50 Hz).
- **Hardware and filtering fingerprints persist above 40 Hz.**
  In MIMIC-IV-ECG metadata (`n = 5,000`), 81.2% (4,061) report `60 Hz notch Baseline
  filter` and 100% report an upper bandwidth of `150 Hz` (`0.005-150 Hz`: 3,757;
  `0.0005-150 Hz`: 830; `0.05-150 Hz`: 413). Accordingly, MIMIC shows the highest
  empirical 60 Hz notch rate (`10.32%` below 0.25), visible 120/180/240 Hz harmonics,
  and an 8.5x higher `150-250 Hz` floor (`0.00102`) than PTB-XL (`0.00012`). Ningbo
  additionally shows a sharp narrowband hardware spur near 187.5 Hz.
- **No heavy low-pass attenuation inside the ECG diagnostic band on Chapman-Ningbo.**
  Both Chapman-Shaoxing and Ningbo retain 96.30% and 95.67% of total power in
  `0.5-40 Hz` and more high-frequency power above 70 Hz (`0.00202` and `0.00199`) than
  PTB-XL (`0.00114`), confirming that PhysioNet `ecg-arrhythmia 1.0.0` provides broad
  raw-like ECG bandwidth rather than aggressively smoothed waveforms.

## 6. Objective Heart Rate Audit (`wfdb.processing.xqrs`)

First, we validated our `wfdb.processing.xqrs` median-RR heart rate estimator on all
5,000 MIMIC-IV-ECG subjects against machine `rr_interval` (after removing 4 sentinel or
missing values; **4,995** paired ECGs). Full table:
[xqrs_mimic_validation.md](tables/xqrs_mimic_validation.md).

- **Spearman rho:** `0.9806` | **Pearson r:** `0.9488`
- **Median absolute error:** `0.52 bpm` (`6.0 ms` RR) | **MAE:** `1.38 bpm`
- **Bias:** `+0.74 bpm` | **Within 5 bpm:** `96.12%` | **Within 10 bpm:** `98.60%`

Second, we applied the validated `xqrs` estimator to 4,000-record samples from PTB-XL,
Chapman-Shaoxing, and Ningbo to test whether the massive cross-hospital `SB` and `NSR`
prevalence shifts reflect true physiology or hospital annotation policy. Full table:
[xqrs_hr_by_rhythm.md](tables/xqrs_hr_by_rhythm.md).

![Phase 1 Objective Heart Rate Audit](figures/xqrs_hr_audit.png)

| Site | Label | Valid HR (`n`) | Median HR (IQR), bpm | `< 60 bpm` (%) | `60 to 100 bpm` (%) | `> 100 bpm` (%) |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: |
| PTB-XL | `SB` | 111 | 48.5 (47.1 to 52.2) | 97.30% | 1.80% | 0.90% |
| Chapman-Shaoxing | `SB` | 1,497 | 55.8 (52.9 to 57.7) | 99.27% | 0.73% | 0.00% |
| Ningbo | `SB` | 1,513 | 55.9 (53.1 to 57.8) | 98.28% | 1.65% | 0.07% |
| PTB-XL | `NSR` | 3,099 | 70.8 (63.2 to 80.0) | **16.30%** | 82.80% | 0.90% |
| Chapman-Shaoxing | `NSR` | 726 | 74.6 (67.7 to 83.1) | **1.24%** | 97.80% | 0.96% |
| Ningbo | `NSR` | 711 | 75.4 (68.0 to 84.5) | **0.84%** | 95.36% | 3.80% |
| PTB-XL | `STach` | 136 | 107.6 (102.9 to 113.6) | 0.00% | 3.68% | 96.32% |
| Chapman-Shaoxing | `STach` | 627 | 108.3 (103.3 to 117.4) | 0.00% | 1.59% | 98.41% |
| Ningbo | `STach` | 630 | 111.5 (104.5 to 124.2) | 0.79% | 1.59% | 97.62% |

**Main Phase 1 diagnostic conclusion (proven label-policy shift on `SB`):**
In PTB-XL, cardiologists predominantly assign `SBRAD` only at deeper bradycardia
(median **48.5 bpm**, 75th percentile 52.2 bpm), leaving **16.30%** of `SR`-labeled
records with objective heart rates below 60 bpm. By contrast, Chapman-Shaoxing and
Ningbo strictly enforce the `< 60 bpm` cutoff (median `SB` heart rate **55.8 to
55.9 bpm**, and only **0.84% to 1.24%** of `NSR` records below 60 bpm). Meanwhile,
`STach` aligns closely across all three hospitals (median 107.6 to 111.5 bpm, > 96%
above 100 bpm). Consequently, zero-shot `SB` transfer from PTB-XL to Chinese cohorts is
structurally penalized by a ~7 bpm annotation boundary shift, making `SB` a clean
empirical testbed for post-hoc threshold recalibration vs. representation adaptation in
Phase 3.

## 7. Open Methodological Decisions Before Phase 2 Training and Protocol Freeze

Before training Phase 2 source baselines and freezing `PROTOCOL.md`, three empirical
findings from Phase 1 require explicit confirmation:

1. **Pediatric records (`age < 18`) in primary evaluation vs. adult sensitivity.**
   After signal QA, `age < 18` makes up 0.61% of PTB-XL, 1.40% of Chapman-Shaoxing,
   3.2% of QA-valid Ningbo, and 0.03% of G12EC. Recommended default: keep all QA-valid
   records in the primary benchmark (preserving standard full-cohort comparability) and
   report an `age >= 18` sensitivity check on Chapman-Shaoxing and Ningbo.
2. **G12EC rhythm-label sparsity (`has_rhythm_label = 56.1%`).**
   Because 43.9% of G12EC records lack an explicit rhythm code, primary AUROC/AUPRC
   remains well-defined over all 10,344 records (treating unannotated codes as
   negative per PhysioNet Challenge 2021 convention), and we can report a secondary
   diagnostic slice on the 5,801 rhythm-annotated G12EC records once `G12EC` is
   unsealed at final evaluation.
3. **Persistence of packed 250 Hz shards for Phase 2/3 GPU runs.**
   Packing all 33 shards (2.23 GiB total) takes ~5 minutes on Colab NVMe. For Phase 2/3
   GPU sessions, we can either persist the 33 `.npz` shards to Google Drive
   (`ecg-shift/shards/`, copied to `/content/` at session start) or regenerate them on
   `/content/` NVMe from PhysioNet zips when starting a GPU session.
