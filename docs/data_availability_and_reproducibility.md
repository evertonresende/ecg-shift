# Data Availability, Licensing Matrix, and End-to-End Reproduction

## 1. Upstream Data Availability and License Provenance

All clinical ECG datasets analyzed in `ecg-shift` are publicly distributed through
PhysioNet. No raw waveform data is redistributed in this repository; all staging
scripts download directly from authoritative PhysioNet versioned URLs onto ephemeral
local NVMe storage.

| Cohort | PhysioNet Project & Version | License | Records (Raw / QA-Valid) | Role in `ecg-shift` | SSL Exposure (`ECG-JEPA`) |
| :--- | :--- | :--- | ---: | :--- | :--- |
| `PTB-XL` | `ptb-xl` `1.0.3` | CC BY 4.0 | `21,799 / 21,798` | Source train (folds 1 to 8), val (fold 9), internal test (fold 10); Track B FLAC `516` | Unseen (supervised source only) |
| `Chapman-Shaoxing` | `ecg-arrhythmia` `1.0.0` (`JS00001..JS10646`) | CC BY 4.0 | `10,246 / 10,231` | Primary development target (`L0` to `L5`), Fair `L5` ablation, multi-seed eval | **SSL-seen** (upstream pretraining) |
| `Ningbo` | `ecg-arrhythmia` `1.0.0` (`JS10647..JS45551`) | CC BY 4.0 | `34,904 / 33,328` | Label-policy diagnostic (`AF` masked + `af_or_afl` sensitivity) | **SSL-seen** (upstream pretraining) |
| `G12EC` | `challenge-2021` `1.0.3` (`training/georgia/g1..g11`) | CC BY 4.0 | `10,344 / 10,277` | Locked single-pass external evaluation gated by SHA-256 Gate 2 | **SSL-unseen & label-unseen** |
| `MIMIC-IV-ECG` | `mimic-iv-ecg` `1.0` (`seed=42`, 5,000 subjects) | **ODbL v1.0** | `5,000 / 5,000` | Strictly non-training: Track B FLAC `516`, Welch PSD, frozen site probe, `xqrs` validation | **SSL-unseen** (never used for training) |

### Licensing Guarantees

- **Code:** MIT License ([LICENSE](../LICENSE)). Clean-room implementations of
  `XResNet1D101`, `InceptionTime1D`, and `ECGJEPAEncoder` with zero GPL-3.0 code.
- **Model Weights (100% CC BY 4.0 Lineage, Publicly Hosted on Hugging Face):** Trained strictly
  on `PTB-XL 1.0.3` plus upstream `ECG-JEPA` pretrained on `ecg-arrhythmia 1.0.0` and
  `CODE-15%`. `MIMIC-IV-ECG` (ODbL v1.0) is strictly excluded from training, tuning,
  and calibration. Six verified `.safetensors` source checkpoints (all 3 canonical Phase
  2 `seed = 42` checkpoints used across Phases 2 to 4 and locked `G12EC`, plus all 3
  `InceptionTime1D` seeds) are publicly hosted on Hugging Face at
  [evertonresende/ecg-shift](https://huggingface.co/evertonresende/ecg-shift) (pinned
  revision SHA `b15d47dffde9e799cd3120a35edd9452510780d9`, verified against
  `SHA256SUMS.txt` and remote LFS SHA-256 digests; automatic one-click gated
  acknowledgment of the non-clinical research notice is enabled on Hugging Face, so
  scripted downloads require an authenticated HF token after accepting). Note that `ecg_jepa_lp_head_ptbxl.safetensors` stores only the
  4,614-parameter linear head and requires the upstream `multiblock_epoch100.pth`
  backbone (not redistributed). Four supplementary Phase 5B multi-seed checkpoints
  (`XResNet1D101` and `ECG-JEPA FT` seeds `137` and `2026`) and Phase 5B per-record
  prediction parquets were not archived from ephemeral Colab NVMe; their historical
  SHA-256 digests and run summaries remain documented in
  [source_checkpoints_model_card.md](model_cards/source_checkpoints_model_card.md) and
  `reports/tables/phase5b_multiseed_*`, and weights can be regenerated via the Phase 5
  command below (non-bit-exact due to TF32, AMP `GradScaler`, and cuDNN).
- **Packed Training Shards vs. Track B Archival Storage:** Packed `.npz` training and
  evaluation shards default to IEEE-754 `float16` physical mV arrays (lossy ~1e-3 mV
  quantization for compact ML staging), whereas Track B validates bit-exact lossless
  16-bit integer archival storage via `wfdb` v7 FLAC format `516`.
- **Upstream `ECG-JEPA` Checkpoint Provenance:**
  - Repository: `sehunfromdaegu/ECG_JEPA` (commit `d937ad2c`, MIT License)
  - Paper: `arXiv:2410.08559v5` (CC BY 4.0)
  - Checkpoint: `multiblock_epoch100.pth` (`341,551,405` bytes)
  - Pinned SHA-256: `61334869f905a7d6de32bc573c60024eaf6efba7c35c0e45fc2ea7d52b6ff66e`

## 2. Exact End-to-End Reproduction Commands

### Local CPU Environment (Locked via `uv.lock`: Audit, Unit Tests, Read-Only Reanalysis, Plotting)

```sh
uv sync --locked --group dev
uv run ruff format --check .
uv run ruff check .
uv run python scripts/run_phase4_g12ec.py --check-gate-only
uv run pytest -v
```

### GPU Execution on Google Colab (T4 / L4 / A100 / H100)

Note: Colab GPU runs preserve Colab's preinstalled CUDA `torch` stack and install
additional ML packages (`peft`, `safetensors`, `wfdb@c22b3e0`, `zstandard`) via
`scripts/colab_bootstrap.sh`, which prints exact installed package versions at startup
(Phase 5 GPU runs executed on `PyTorch 2.16.0+cu132`, `wfdb@c22b3e0` [package metadata `7.0.0`, released in `7.1.0`], `peft 0.22.0`).

```sh
# 0. Bootstrap Colab environment and verify Gate 0 GPU parity
bash scripts/colab_bootstrap.sh

# 1. Phase 1 + Track B: manifests, Table 1, Welch PSD, xqrs audit, 26,799 FLAC 516 roundtrips
python3 scripts/run_phase1_colab.py --stage-root /content/ecg_shift_stage --out-dir /content/ecg_shift_phase1
python3 scripts/analyze_track_b_flac.py --input-parquet /content/ecg_shift_phase1/manifests/flac516_per_record.parquet

# 2. Phase 2: PTB-XL source training (XResNet1D101, ECG-JEPA LP/FT), L0/L1, 4-site probe
python3 scripts/run_phase2_colab.py --stage-root /content/ecg_shift_stage --out-dir /content/ecg_shift_phase2

# 3. Phase 3: Label-budgeted adaptation ladder (L0-L5) on Chapman-Shaoxing and Ningbo
python3 scripts/run_phase3_colab.py --stage-root /content/ecg_shift_stage --out-dir /content/ecg_shift_phase3

# 4. Phase 4 (Single-Pass Locked External Evaluation on G12EC after Gate 2 freeze)
python3 scripts/run_phase4_g12ec.py --check-gate-only
python3 scripts/run_phase4_g12ec.py --stage-root /content/ecg_shift_stage --out-dir /content/ecg_shift_phase4

# 5. Phase 5 (Fair L5+BCTS ablation, 3-seed source + InceptionTime1D, Track B multi-codec)
#    Strictly excludes locked G12EC.
python3 scripts/run_phase5_gpu_mit_upgrades.py --stage-root /content/ecg_shift_stage --out-dir /content/ecg_shift_phase5
```

> **Phase 5B Re-Execution Note:** `run_phase5_gpu_mit_upgrades.py` writes outputs to
> `/content/ecg_shift_phase5` by default so repository tables under `reports/tables/` are
> never overwritten. When pre-existing `.safetensors` files are already present in
> `--out-dir/checkpoints/`, the script reuses them without retraining (recording
> `best_epoch = -1` and `NaN` validation AUROC for reused `InceptionTime1D` checkpoints,
> and fixed reference metadata `(9, 0.9874)` / `(3, 0.9872)` for `seed = 42`), while any
> newly trained seeds will produce fresh non-bit-exact SHA-256 digests under TF32/AMP.
> Do not overwrite `reports/tables/phase5b_*`; treat any new GPU run as a separate
> replication artifact.

### Read-Only Post-Hoc Reanalysis and Publication Figures (CPU)

```sh
uv run python scripts/reanalyze_saved_predictions.py --repo-dir . --scratch-dir <path-to-saved-predictions>
uv run python scripts/render_publication_figures.py --repo-dir . --scratch-dir <path-to-saved-predictions>
```

## 3. Cryptographic Audit Trail

- Frozen pre-registration digest: [configs/frozen_g12ec_lock.json](../configs/frozen_g12ec_lock.json)
- Single-pass execution receipt: [reports/tables/phase4_g12ec_audit_receipt.json](../reports/tables/phase4_g12ec_audit_receipt.json)
- Enriched code, prediction-parquet, and table SHA-256 addendum:
  [reports/tables/phase4_g12ec_audit_receipt_v2.json](../reports/tables/phase4_g12ec_audit_receipt_v2.json)
- Superseded initial Holm table note:
  [reports/tables/phase4_g12ec_hypotheses_holm.csv](../reports/tables/phase4_g12ec_hypotheses_holm.csv)
  is preserved unmodified for cryptographic continuity in `receipt_v2` and is
  **superseded** by the separated 6-test primary family
  [g12ec_primary_preregistered_hypotheses.csv](../reports/tables/g12ec_primary_preregistered_hypotheses.csv)
  and exploratory table
  [g12ec_exploratory_comparisons.csv](../reports/tables/g12ec_exploratory_comparisons.csv).
