# Phase 0 Audit Report (`ecg-shift`)

Evidence log closing the 5 mandatory Phase 0 checks before any GPU training or
storage benchmarking begins. All numbers below were measured directly from
upstream repositories, lightweight metadata tables, and streamed WFDB samples
without downloading full datasets to the local VPS.

Research and engineering benchmark only. Not a medical device.

## Executive Summary and Blocking Findings

1. **`ECG-JEPA` license and architecture:** Upstream code (`sehunfromdaegu/ECG_JEPA`,
   commit `d937ad2c`) is MIT licensed, the paper (`arXiv:2410.08559v5`) is CC BY 4.0,
   and the published `multiblock_epoch100.pth` checkpoint was pretrained only on
   CC BY 4.0 datasets (`ecg-arrhythmia 1.0.0` + `CODE-15%`). No license blocker
   stops open Hugging Face release of downstream weights/adapters, provided we
   keep our encoder clean-room MIT and never copy upstream `ptbxl_utils.py`
   (which derives from GPL-3.0 `helme/ecg_ptbxl_benchmarking`).
2. **ADC gain and physical units:** All 4 sites use `500 Hz`, `5000` samples
   (10 s), `baseline = 0`, and physical unit `mV`. However, `MIMIC-IV-ECG` uses
   `adc_gain = 200.0 ADU/mV` (`5 uV/LSB`), whereas `PTB-XL`, `Chapman-Ningbo`,
   and `G12EC` all use `1000.0 ADU/mV` (`1 uV/LSB`). Reading physical `mV`
   signals is mandatory to prevent a 5x scale shift.
3. **Channel names (`sig_name`) and lead order:** `MIMIC-IV-ECG` stores `aVF`
   before `aVL` in 40/40 sampled records (swapped relative to canonical order).
   `PTB-XL` stores uppercase `AVR`, `AVL`, `AVF` in 40/40 sampled `records500`
   files. Selection by normalized `sig_name` is strictly required.
4. **Raw vs. filtered signal in `Chapman-Ningbo`:** Welch PSD over 50 streamed
   records shows that `ecg-arrhythmia 1.0.0` on PhysioNet is NOT heavily
   bandpass/wavelet denoised. It retains strong 50 Hz mains peaks (26.0% of
   records >3x flank median, max 130.9x), low-frequency baseline drift
   (median 2.53% power in 0 to 0.5 Hz, max 47.6%), and higher 70 to 150 Hz
   power than `PTB-XL` and `G12EC`.
5. **Major label-policy findings (resolved and encoded in Phase 0):**
   - **Ningbo `AF` vs. `AFL` coding collapse in `ecg-arrhythmia 1.0.0`:** In
     `JS00001..JS10646` (Chapman-Shaoxing; 10,646 records in Challenge 2021,
     n=454 sampled headers in `ecg-arrhythmia 1.0.0`), `AF` (`164889003`)
     appears in 16.08% sampled (1,780 / 16.72% exact in Challenge 2021) and
     `AFL` (`164890007`) in 3.96% sampled (445 / 4.18% exact). In
     `JS10647..JS45551` (Ningbo; 34,905 records in Challenge 2021, n=1,546
     sampled headers in `ecg-arrhythmia 1.0.0`), **`AF` (`164889003`) has 0
     positives (0.00% sampled and exact)** while **`AFL` (`164890007`) jumps
     to 21.73% sampled (7,615 / 21.82% exact)**. Note that `ecg-arrhythmia
     1.0.0` contains 45,152 records total (399 fewer than the combined
     Challenge 2021 total of 45,551). Evaluating or adapting primary class
     `AF` on pooled Chapman-Ningbo with Ningbo treated as `AF = 0` would
     corrupt `AF` metrics and calibration with thousands of false negatives.
   - **PTB-XL rhythm likelihood convention:** Rhythm SCP codes (`SR`, `SBRAD`,
     `STACH`, `AFIB`) carry `likelihood = 0.0` in `ptbxl_database.csv` (meaning
     "likelihood not scored", not "negative"). Filtering `likelihood > 0` would
     drop 100% of `SR`/`SBRAD` and 96.8% of `AFIB`.
   - **G12EC rhythm label coverage is 51.14%** (112/219 sampled headers),
     compared with 96.47% in `PTB-XL` and 99.85% in `Chapman-Ningbo`.
   - **Block subtype asymmetry:** `PTB-XL` has 2.07x more `IRBBB` (1,118) than
     `CRBBB` (541), whereas `Chapman-Shaoxing` has 0 `IRBBB` and 0 `ILBBB`.

---

## 1. ECG-JEPA Audit (`sehunfromdaegu/ECG_JEPA`)

Inspected directly from GitHub commit `d937ad2c2c8a1e22856ce7e4a23a30f84a71217c`
(pushed 2025-05-29), `arXiv:2410.08559v5`, and Zenodo record `4916206`.

### 1.1 Code, Paper, and Checkpoint Licensing

| Artifact | Source | Verified License | Notes |
| --- | --- | --- | --- |
| Upstream repository | `sehunfromdaegu/ECG_JEPA` (`license` file) | MIT License (`Copyright (c) 2024 Sehun Kim`) | Applies to `ecg_jepa.py`, `models.py`, `pos_encoding.py`, `pretrain_ECG_JEPA.py`, `ecg_data.py`, `linear_probe_utils.py`. |
| Upstream `ptbxl_utils.py` | Inside `sehunfromdaegu/ECG_JEPA` | Derived from `helme/ecg_ptbxl_benchmarking` (GPL-3.0) | Lines 381 and 419 cite `helme/ecg_ptbxl_benchmarking`. Excluded; zero code copied into `ecg-shift`. |
| Paper | `arXiv:2410.08559v5` | CC BY 4.0 | Verified on arXiv abstract page. |
| Pretraining corpus 1 | PhysioNet `ecg-arrhythmia 1.0.0` (`LICENSE.txt`) | CC BY 4.0 | 43,240 valid 10 s records used in pretraining. |
| Pretraining corpus 2 | Zenodo `10.5281/zenodo.4916206` (`CODE-15%`) | CC BY 4.0 | 130,900 valid 10 s records used in pretraining. |
| Published checkpoint | `multiblock_epoch100.pth` (Drive ID `1gMOT4xjQQg0GZkY1iE6NuDzua4ALw00l`, `341,551,405` bytes, SHA-256 `61334869f905a7d6de32bc573c60024eaf6efba7c35c0e45fc2ea7d52b6ff66e`) | Distributed via MIT repo README (no separate checkpoint license file) | Pretrained on Chapman-Ningbo + CODE-15% only (`shao+code15` in `downstream_tasks/finetuning.py:250`). Binary zip/pickle opcode inspection (`pickletools.genops`, no pickle execution) confirmed exact 1:1 keys and shapes with `ECGJEPAEncoder` including `qkv_bias=False`. The MIMIC-IV-ECG scaling experiment in Appendix A.1 is separate and not the released checkpoint. |

Compatibility verdict: Compatible with open Hugging Face release of downstream
fine-tuned/adapted checkpoints under MIT + CC BY 4.0 attribution. We document
the caveat that Google Drive hosts `multiblock_epoch100.pth` without a separate
model-card license file beyond the repository MIT license.

### 1.2 Exact `nn.Linear` Layers for `peft.LoraConfig`

In `models.py:load_encoder`, the released encoder is instantiated with
`encoder_embed_dim=768`, `encoder_depth=12`, `encoder_num_heads=16`,
`mlp_ratio=4.0`, `qkv_bias=False`, `c=8`, `p=50`, `t=50`, `pos_type="sincos"`.

Inside `MaskTransformer` (`ckpt["encoder"]`), there are **49 `nn.Linear` modules**:

- Patch projection (1 layer, keep frozen outside LoRA):
  - `W_P`: `nn.Linear(50, 768, bias=True)`
- 12 Transformer blocks (`encoder_blocks.blocks.0` through `encoder_blocks.blocks.11`, 48 layers total):
  - `encoder_blocks.blocks.{i}.attn.qkv`: `nn.Linear(768, 2304, bias=False)`
  - `encoder_blocks.blocks.{i}.attn.proj`: `nn.Linear(768, 768, bias=True)`
  - `encoder_blocks.blocks.{i}.mlp.fc1`: `nn.Linear(768, 3072, bias=True)`
  - `encoder_blocks.blocks.{i}.mlp.fc2`: `nn.Linear(3072, 768, bias=True)`

Key implementation findings verified in `ecg_jepa.py`:

- **CroPA mechanism (`MaskTransformer._cross_attention_mask`):** CroPA is a
  fixed `(400, 400)` binary attention mask applied inside standard attention
  (`qkv`/`proj`). Each token `(lead_i, patch_p)` attends to all 50 patches in
  `lead_i` and all 8 leads at time `patch_p` (57 active entries per row). It
  adds no extra `nn.Linear` module.
- **Repeated positional addition (`Encoder_Block.forward`, line 138):**
  `pos_embed` is added to `x` inside **every** transformer block
  (`block(x + pos, attention_mask)`), not only at block 0. Our clean-room
  wrapper `src/ecg_shift/models/ecg_jepa.py` preserves this exact behavior.
- **Recommended `peft.LoraConfig` targets:**
  - Attention only (24 layers): `target_modules=["qkv", "proj"]`
  - Attention + MLP (48 layers): `target_modules=["qkv", "proj", "fc1", "fc2"]`
  - Classification head: `modules_to_save=["head"]`

### 1.3 Expected Lead Order and Input Normalization

- **Lead order:** `["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]`
  (`ecg_data.py:125`, `ecg_data.py:226`, `ecg_data.py:254`).
- **Input tensor shape:** `(B, 8, 2500)` (`float32`, 10 s at `250 Hz`).
  Representation output is global average pooling over all 400 tokens:
  `(B, 768)`.
- **Normalization in official scripts:**
  - Pretraining (`pretrain_ECG_JEPA.py`) and linear evaluation
    (`downstream_tasks/linear_eval.py`) feed **raw physical amplitude in `mV`**
    with **no per-record or per-lead z-score** and **no bandpass filtering**.
  - Downstream fine-tuning (`downstream_tasks/finetuning.py:117-118`) applies
    a 5th-order Butterworth `sosfiltfilt` bandpass (`0.67 Hz` highpass +
    `40 Hz` lowpass) during training and evaluation, still **without z-score**.
  - Section C.3 of `arXiv:2410.08559v5` explicitly contrasts this with `ECG-FM`
    (which requires per-sample z-score on 5 s crops).
- **Operational consequence:** `ecg-shift` must preserve physical `mV` units
  for `ECG-JEPA` and never apply z-score normalization to its inputs.

---

## 2. ADC Gains, Physical Units, and Headers Across All 4 Sites

Streamed inspection using `wfdb` 7.0.0 (`wfdb.read_record(..., layout="uniform", kind="physical")`):
40 records from `PTB-XL 1.0.3` (stratified across sites and devices, plus 5
`records100` checks), 50 waveforms + 2,000 `.hea` files from `Chapman-Ningbo`
(`ecg-arrhythmia 1.0.0`), 40 waveforms + 219 `.hea` files from `G12EC`
(`challenge-2021 1.0.3/training/georgia`), and 40 waveforms from 40 distinct
subjects in `MIMIC-IV-ECG 1.0` (sampled via HTTP range requests over
`record_list.csv`).

| Site | Inventory | Sample Audited | `fs` (Hz) | `sig_len` | `adc_gain` (ADU/mV) | `baseline` | `units` | WFDB Format | Median `p_std` (mV) | Header Metadata Comments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `PTB-XL 1.0.3` (`records500`) | 21,799 records (18,869 patients) | 40 waveforms | 500 (40/40) | 5000 (40/40) | `1000.0` (40/40) | `0` (40/40) | `mV` (40/40) | `16` (`.dat`) | 0.2014 | None in `.hea`; tabular in `ptbxl_database.csv` (`age=300` for `>=90` in 293 rows) |
| `Chapman-Ningbo` (`ecg-arrhythmia 1.0.0`) | 45,152 records (452 subdirs) | 50 waveforms + 2,000 `.hea` | 500 (2000/2000) | 5000 (2000/2000) | `1000.0` (2000/2000) | `0` (2000/2000) | `mV` (2000/2000) | `16+24` (`.mat`) | 0.1947 | `#Age`, `#Sex`, `#Dx`, `#Rx`, `#Hx`, `#Sx` (no space after `#`; `2/2000` `Age: NaN`) |
| `G12EC` (`challenge-2021 1.0.3`) | 10,344 records (`g1` to `g11`) | 40 waveforms + 219 `.hea` | 500 (219/219) | 5000 (219/219) | `1000.0` (219/219) | `0` (219/219) | `mV` (219/219) | `16x1+24` (`.mat`) | 0.1759 | `# Age`, `# Sex`, `# Dx`, `# Rx`, `# Hx` (space after `#`; `3/219` `Age: NaN`) |
| `MIMIC-IV-ECG 1.0` | 1,000 `p10xx..p19xx` dirs | 40 waveforms (40 subjects) | 500 (40/40) | 5000 (40/40) | **`200.0`** (40/40) | `0` (40/40) | `mV` (40/40) | `16` (`.dat`) | 0.1579 | `# <subject_id>: ...`; tabular in `record_list.csv` and `machine_measurements.csv` |

Observed data quality edge cases in real samples:

- **MIMIC-IV-ECG ADC resolution:** `200.0 ADU/mV` (`5 uV/LSB`) is 5x coarser
  than the `1000.0 ADU/mV` (`1 uV/LSB`) used in the other three sites.
- **MIMIC-IV-ECG missing samples and sentinels:** 1/40 sampled waveforms
  contained physical `NaN` (WFDB digital missing sentinel `-32768`). Across
  488 sampled rows of `machine_measurements.csv`, sentinel `29999` appeared
  directly in `rr_interval` (1/488) and `p_end` (confirmed in row 5 of header
  peek), validating our sentinel sanitization plan (`29999`, `32767`, `65535`).
- **Chapman-Ningbo zeroed precordial leads and non-standard dates:** Sample
  `JS11400` (`WFDBRecords/12/120/JS11400`) has `V1` through `V6` identically
  zero (`init_value=0, checksum=0`). Records such as `JS08553` and `JS08648`
  contain header timestamp `24-Mar-2021 05:42:36`, which emits a benign `wfdb`
  `UserWarning` while still decoding signals cleanly.
- **PTB-XL `records100`:** 5/5 sampled records confirm `100 Hz`, `1000` samples,
  `1000.0 ADU/mV`, `mV`, and uppercase `AVR`/`AVL`/`AVF`. All `ecg-shift`
  experiments use `records500` resampled to `250 Hz` via `resample_poly`.

---

## 3. Channel Names (`sig_name`) and Lead Order by Site

| Site | Observed Exact `sig_name` Order | Matches Canonical 12-Lead Order? | Required Alias / Reordering |
| --- | --- | --- | --- |
| `PTB-XL 1.0.3` (40/40 `hr`, 5/5 `lr`) | `['I', 'II', 'III', 'AVR', 'AVL', 'AVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']` | Yes (order), **No (case)** | Map `AVR -> aVR`, `AVL -> aVL`, `AVF -> aVF` |
| `Chapman-Ningbo` (2000/2000 `.hea`, 50/50 wf) | `['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']` | Yes | None needed (canonical) |
| `G12EC` (219/219 `.hea`, 40/40 wf) | `['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']` | Yes | None needed (canonical) |
| `MIMIC-IV-ECG 1.0` (40/40 wf) | `['I', 'II', 'III', 'aVR', 'aVF', 'aVL', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']` | **No (`aVF` and `aVL` swapped in 40/40)** | Must reorder by `sig_name` before any 12-lead operation |

Example verbatim `MIMIC-IV-ECG` header lines (`files/p1000/p10000635/s44095784/44095784.hea`):

```text
44095784.dat 16 200.0(0)/mV 16 0 0 2135 0 aVR
44095784.dat 16 200.0(0)/mV 16 0 4 63565 0 aVF
44095784.dat 16 200.0(0)/mV 16 0 -8 2215 0 aVL
```

`src/ecg_shift/data/wfdb_io.py` enforces case-insensitive alias normalization
(`AVR`/`AVL`/`AVF`, optional `Lead ` prefix), raises `ValueError` on missing
or duplicated canonical leads, and never indexes leads by numeric position.

---

## 4. Signal Spectral Audit: Raw vs. Filtered `Chapman-Ningbo` and 50 Hz vs. 60 Hz

Welch PSD (`nperseg = 2000`, 4 s Hann window at `500 Hz`, averaged across all
12 leads) computed on streamed waveforms from all 4 sites. Mains peak ratio is
defined as `max(PSD[f0 +/- 1 Hz]) / median(PSD[flanks 2 to 5 Hz away])`.

| Site (`n` records) | Grid (Hz) | Median `50 Hz` Peak Ratio (max) | `% > 3x` at `50 Hz` | Median `60 Hz` Peak Ratio (max) | `% > 3x` at `60 Hz` | Median `0 to 0.5 Hz` Frac | Median `0.5 to 40 Hz` Frac | Median `70 to 150 Hz / ECG` | Median `150 to 250 Hz / ECG` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `PTB-XL 1.0.3` (`n=40`) | 50 | 1.69 (7.79) | 10.0% | 1.57 (4.40) | 2.5% | 0.0305 | 0.9620 | 0.00121 | 0.00012 |
| `Chapman-Ningbo` all (`n=50`) | 50 | **2.10 (130.86)** | **26.0%** | 1.71 (60.04) | 10.0% | 0.0253 | 0.9515 | **0.00246** | **0.00031** |
| `Chapman` `JS<=10646` (`n=12`) | 50 | 1.88 (82.64) | 25.0% | 1.56 (60.04) | 8.3% | 0.0205 | 0.9682 | 0.00272 | 0.00036 |
| `Ningbo` `JS>10646` (`n=38`) | 50 | 2.23 (130.86) | 26.3% | 1.75 (35.46) | 10.5% | 0.0264 | 0.9501 | 0.00241 | 0.00031 |
| `G12EC` (`n=40`) | 60 | 1.67 (25.31) | 15.0% | **1.73 (354.41)** | **22.5%** | 0.0247 | 0.9668 | 0.00165 | 0.00018 |
| `MIMIC-IV-ECG` (`n=40`) | 60 | 1.59 (9.67) | 2.5% | 1.46 (54.54) | **10.0%** | **0.0087** | **0.9790** | **0.00302** | **0.00096** |

Key spectral conclusions:

1. **`Chapman-Ningbo` (`ecg-arrhythmia 1.0.0`) is raw acquisition data, not
   post-hoc denoised:** Both the Chapman-Shaoxing (`JS<=10646`) and Ningbo
   (`JS>10646`) subsets show nearly identical spectra, retaining strong 50 Hz
   mains peaks (`26%` >3x, up to `130.9x`), substantial baseline wander below
   `0.5 Hz` (up to `47.6%` of total signal power), and roughly 2x higher
   `70 to 150 Hz` energy than `PTB-XL`. Only 12% show a trough compatible with
   a 50 Hz notch (`notch_50hz < 0.25`).
2. **Geographic mains separation is confirmed:** `PTB-XL` (Germany) and
   `Chapman-Ningbo` (China) peak at `50 Hz`, whereas `G12EC` (Georgia, US) and
   `MIMIC-IV-ECG` (Boston, US) peak at `60 Hz`.
3. **MIMIC-IV-ECG cart filtering matches PSD:** Across 488 sampled rows of
   `machine_measurements.csv`, 83.6% (408/488) declare
   `filtering = "60 Hz notch Baseline filter"` and 77.9% (380/488) declare
   `bandwidth = "0.005-150 Hz"`. This explains why MIMIC has the lowest
   `0 to 0.5 Hz` drift (0.87%, ~3x below all other sites) while showing the
   highest `150 to 250 Hz` noise floor (8x `PTB-XL`), driven by 5x coarser
   `200 ADU/mV` quantization noise.

---

## 5. Class Counts, Block Subtypes (`IRBBB`/`ILBBB`), Rhythm Coverage, and Conflicts

### 5.1 PTB-XL 1.0.3 Exact Counts (`ptbxl_database.csv`, N = 21,799)

Presence counts (`code in scp_codes`) across official folds. Note that rhythm
codes carry `likelihood = 0.0` in PTB-XL by design (`SR`: 0/16,748 have
`likelihood > 0`; `SBRAD`: 0/637; `STACH`: 4/826; `AFIB`: 48/1,514), whereas
100% of `1AVB`, `CLBBB`, `CRBBB`, `IRBBB`, and `ILBBB` have `likelihood > 0`.

| Class / Code | Role | Total (21,799) | Prevalence | Train Folds 1 to 8 (17,418) | Val Fold 9 (2,183) | Test Fold 10 (2,198) |
| --- | --- | --- | --- | --- | --- | --- |
| `AF` (`AFIB`) | Primary | 1,514 | 6.95% | 1,211 | 151 | 152 |
| `SB` (`SBRAD`) | Primary | 637 | 2.92% | 509 | 64 | 64 |
| `STach` (`STACH`) | Primary | 826 | 3.79% | 661 | 83 | 82 |
| `1AVB` (`1AVB`) | Primary | 793 | 3.64% | 634 | 80 | 79 |
| `LBBB` (`CLBBB`) | Primary | 536 | 2.46% | 428 | 54 | 54 |
| `RBBB` (`CRBBB`) | Primary | 541 | 2.48% | 432 | 55 | 54 |
| `NSR` (`SR`) | Descriptive | 16,748 | 76.83% | 13,404 | 1,670 | 1,674 |
| `AFL` (`AFLT`) | Descriptive | 73 | 0.33% | 59 | 7 | 7 |
| `IRBBB` | Subtype audit | **1,118** | **5.13%** | 894 | 112 | 112 |
| `ILBBB` | Subtype audit | 77 | 0.35% | 62 | 7 | 8 |
| `LAFB` | Confounder audit | 1,623 | 7.45% | 1,298 | 163 | 162 |
| `LPFB` | Confounder audit | 177 | 0.81% | 141 | 18 | 18 |
| `IVCD` | Confounder audit | 787 | 3.61% | 630 | 78 | 79 |
| `LPR` | Confounder audit | 340 | 1.56% | 272 | 34 | 34 |

PTB-XL rhythm coverage and label conflicts (all 21,799 records):

- Any rhythm statement present (`scp_statements.rhythm == 1.0`): **21,030 / 21,799 (96.47%)**; 769 records (3.53%) have no rhythm label.
- Conflicts: `SR + AFIB = 0`, `SR + SBRAD = 0`, `SR + STACH = 0`, `SBRAD + STACH = 0`, `CLBBB + ILBBB = 0`; `SR + AFLT = 5`, `AFIB + AFLT = 17`, `CRBBB + IRBBB = 1`.

### 5.2 Cross-Site Inventory: Chapman-Shaoxing, Ningbo, and G12EC

Exact inventory totals from PhysioNet Challenge 2021 official SNOMED-CT tables
(`dx_mapping_scored.csv` and `dx_mapping_unscored.csv`), cross-checked against
direct header streaming of **2,000 `.hea` files** in `ecg-arrhythmia 1.0.0`
(454 in `JS00001..JS10646` and 1,546 in `JS10647..JS45551`) and **219 `.hea`
files** in `challenge-2021 1.0.3/training/georgia` (inventory only, no tuning).

| Class | SNOMED-CT Code(s) | PTB-XL Exact (21,799) | Chapman-Shaoxing Exact (10,646) | Ningbo Exact (34,905) | G12EC Exact (10,344) | `ecg-arrhythmia` Sample `JS<=10646` (n=454) | `ecg-arrhythmia` Sample `JS>10646` (n=1,546) | G12EC Sample (n=219) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `AF` | `164889003` | 1,514 (6.95%) | 1,780 (16.72%) | **0 (0.00%)** | 570 (5.51%) | 73 (16.08%) | **0 (0.00%)** | 14 (6.39%) |
| `SB` | `426177001` | 637 (2.92%) | 3,889 (36.53%) | 12,670 (36.30%) | 1,677 (16.21%) | 169 (37.22%) | 560 (36.22%) | 40 (18.26%) |
| `STach` | `427084000` | 826 (3.79%) | 1,568 (14.73%) | 5,687 (16.29%) | 1,261 (12.19%) | 69 (15.20%) | 253 (16.36%) | 20 (9.13%) |
| `1AVB` | `270492004` | 793 (3.64%) | 247 (2.32%) | 893 (2.56%) | 769 (7.43%) | 12 (2.64%) | 39 (2.52%) | 20 (9.13%) |
| `LBBB` (union) | `164909002` + `733534002` | 536 (2.46%) | 205 (1.93%) | 248 (0.71%)* | 231 (2.23%) | 11 (2.42%) | 11 (0.71%) | 6 (2.74%) |
| `RBBB` (union) | `59118001` + `713427006` | 541 (2.48%) | 454 (4.26%) | 1,291 (3.70%)* | 570 (5.51%)* | 21 (4.63%) | 62 (4.01%) | 16 (7.31%)* |
| `NSR` | `426783006` | 16,748 (76.83%) | 1,826 (17.15%) | 6,299 (18.05%) | 1,752 (16.94%) | 92 (20.26%) | 279 (18.05%) | 32 (14.61%) |
| `AFL` | `164890007` | 73 (0.33%) | 445 (4.18%) | **7,615 (21.82%)** | 186 (1.80%) | 18 (3.96%) | **336 (21.73%)** | 1 (0.46%) |
| `IRBBB` | `713426002` | **1,118 (5.13%)** | **0 (0.00%)** | 246 (0.70%) | **407 (3.93%)** | 0 (0.00%) | 11 (0.71%) | 10 (4.57%) |
| `ILBBB` | `251120003` | 77 (0.35%) | **0 (0.00%)** | 6 (0.02%) | **86 (0.83%)** | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |

*Note on `LBBB`/`RBBB` SNOMED equivalence:* Starred Challenge 2021 exact totals
are marginal sums (upper bounds) of `164909002 + 733534002` for `LBBB` (Ningbo:
35 + 213 = 248) and `59118001 + 713427006` for `RBBB` (Ningbo: 195 + 1,096 =
1,291; G12EC: 542 + 28 = 570). Records can occasionally carry both codes: in
the 219-header G12EC sample, 1 record carried both `59118001` and `713427006`,
so the deduplicated union count is 16 while individual code counts are 16 and 1.
Also note that `ecg-arrhythmia 1.0.0` holds 45,152 records in total versus
45,551 across the separate Challenge 2021 Chapman-Shaoxing (10,646) and Ningbo
(34,905) archives (399 records dropped in `ecg-arrhythmia 1.0.0`).

Cross-site rhythm coverage and conflicts measured directly on headers:

- **`Chapman-Ningbo` (`n=2,000` `.hea`):** Rhythm coverage = **99.85%** (1,997/2,000). Conflicts: `NSR + AF = 0`, `NSR + AFL = 2`, `AF + AFL = 0`, `SB + STach = 0`.
- **`G12EC` (`n=219` `.hea`):** Rhythm coverage = **51.14%** (112/219). Conflicts: `0` across all tracked pairs (`NSR+AF`, `NSR+AFL`, `AF+AFL`, `SB+STach`).

### 5.3 Resolved Phase 0 Protocol Decisions (Implemented in Code and Docs)

1. **Handling Ningbo `AF`/`AFL` in `Chapman-Ningbo` (Resolved):** Confirmed
   directly in `ecg-arrhythmia 1.0.0` headers (`JS10647..JS45551`): Ningbo has
   0 `AF` (`164889003`) labels and 7,615 `AFL` (`164890007`) labels (~21.8%).
   Adopted protocol:
   - Use **Chapman-Shaoxing (`JS00001..JS10646`, ~10,646 records; exact
     `ecg-arrhythmia 1.0.0` count finalized by the Phase 1 full manifest)** as
     the primary development cohort for the `L0` to `L5` adaptation ladder
     across all 6 primary classes so label budget `N` stays strictly equal
     across classes.
   - Keep **Ningbo (`JS10647..JS45551`)** as a separate label-policy shift
     diagnostic cohort where `parse_snomed_labels(..., cohort_subset="ningbo")`
     explicitly masks `AF` (`primary["AF"] = None`, `primary_mask["AF"] = False`)
     while evaluating the 5 valid primary classes plus the `AF_or_AFL`
     sensitivity endpoint.
2. **PTB-XL label parser rule (Resolved):** Implemented in
   `src/ecg_shift/cohort/labels.py:parse_ptbxl_labels`. Rhythm classes (`AFIB`,
   `SBRAD`, `STACH`, `SR`, `AFLT`) are parsed strictly by key membership
   (`code in scp_codes`), while diagnostic likelihood filtering remains
   configurable (`min_diagnostic_likelihood >= 0`; at `>= 50`, 98.7% to 100% of
   `1AVB`/`CLBBB`/`CRBBB`/`IRBBB`/`ILBBB` remain intact: `ILBBB` 76/77 =
   98.70%, `1AVB` 790/793 = 99.62%, `IRBBB` 1,115/1,118 = 99.73%, `CRBBB`
   540/541 = 99.82%, `CLBBB` 536/536 = 100.0%).
3. **SNOMED union for bundle branch blocks (Resolved):** Implemented in
   `src/ecg_shift/cohort/labels.py:parse_snomed_labels`: maps
   `{164909002, 733534002} -> LBBB` and `{59118001, 713427006} -> RBBB`, while
   retaining `irbbb` (`713426002`), `ilbbb` (`251120003`), and
   `has_rhythm_label` as explicit audit columns.
4. **Zero-lead, missing-sample, age, and RR sentinel QA gates (Resolved):**
   Implemented `check_signal_quality` in `src/ecg_shift/data/wfdb_io.py` (flags
   all-zero/flatline leads like `JS11400` and `NaN`/`Inf`/masked samples like
   1/40 MIMIC-IV-ECG records) plus `sanitize_age` (`>= 90` and `300` top-coded)
   and `sanitize_mimic_rr_interval` (`29999`, `32767`, `65535` removed) in
   `src/ecg_shift/cohort/labels.py`.
5. **Checkpoint integrity and attribution governance (Resolved):** Pinned exact
   `multiblock_epoch100.pth` SHA-256
   (`61334869f905a7d6de32bc573c60024eaf6efba7c35c0e45fc2ea7d52b6ff66e`,
   `341,551,405` bytes) in `src/ecg_shift/models/ecg_jepa.py`,
   `scripts/colab_bootstrap.sh`, and `notebooks/00_colab_phase0_t4_check.ipynb`
   with pre-load verification before `torch.load`, and documented the full MIT
   + CC BY 4.0 attribution chain in `README.md`.

---

## 6. Gate 0 Live Validation on Google Colab Tesla T4

Executed `scripts/colab_bootstrap.sh` and the full verification suite on a live
Google Colab GPU runtime (`Tesla T4`, `15,360 MiB` VRAM, driver `580.82.07`,
Python `3.13.18`, `torch 2.14.1+cu130`, `peft 0.22.0`, `wfdb 7.0.0`):

| Check | Measured Result on Tesla T4 | Status |
| --- | --- | --- |
| Environment bootstrap (`scripts/colab_bootstrap.sh`) | Detected preinstalled CUDA `torch>=2.4` stack, installed only 7 missing packages + editable `ecg-shift` in ~15 s (`exit 0`) | Passed |
| `multiblock_epoch100.pth` download and SHA-256 | `341,551,405` bytes downloaded at 188 MB/s; SHA-256 matched `61334869f905a7d6de32bc573c60024eaf6efba7c35c0e45fc2ea7d52b6ff66e` | Passed |
| `ECGJEPAEncoder` checkpoint load (`strict=True`) | 49 `nn.Linear` modules verified (`W_P` + 12 blocks of `qkv`, `proj`, `fc1`, `fc2`) | Passed |
| Clean-room vs. upstream `sehunfromdaegu/ECG_JEPA` (`d937ad2c`) parity | **`max_abs_diff = 0.00e+00`** on `(4, 8, 2500)` CUDA tensor | Passed |
| `ECG-JEPA` + LoRA (`r=8`, `qkv`/`proj`, `modules_to_save=["head"]`) | `446,982 / 85,826,316` trainable (`0.5208%`); `AMP fp16` + `fp32` forward/backward/`AdamW.step()` OK (`lora_B_norm = 25.6272`) | Passed |
| Arm S `merge_lora_fp32()` parity on non-zero LoRA weights | `max_abs_diff = 9.54e-07` (`< 1e-4` threshold) | Passed |
| Bare `ECGJEPAEncoder` + LoRA (`r=4`, `qkv`/`proj`/`fc1`/`fc2`) | `589,824 / 85,964,544` trainable (`0.6861%`), automatic `modules_to_save=None` | Passed |
| Clean-room `XResNet1D101` (8-lead and 12-lead) | 8-lead `33,045,766` params, 12-lead `33,046,406` params, `feats=(4, 4096)`, `logits=(4, 6)`, forward + backward + short-input guard OK | Passed |
| Peak CUDA memory (`B=4`, `2500` samples) | `1,581.1 MiB` in bootstrap check (`2,024.6 MiB` across full validation) | Passed |
| Full `pytest -v` suite on Colab Python 3.13 + CUDA | `22 passed, 1 skipped` (CPU-only no-torch guard skipped as expected) | Passed |
