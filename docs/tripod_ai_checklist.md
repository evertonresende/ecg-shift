# TRIPOD+AI Reporting Checklist for `ecg-shift`

This checklist maps the **TRIPOD+AI** (Collins et al., *BMJ* 2024) transparent
reporting items onto exact artifacts in `ecg-shift` so reviewers can audit every
claim end to end.

| Section / Item | Status | Exact Location & Evidence in `ecg-shift` |
| :--- | :---: | :--- |
| **Title & Abstract** (identify benchmark, target endpoints, external validation) | Done | `reports/manuscript.md` (Title, Abstract), `README.md` |
| **Background & Objectives** (specify clinical & methodological shift problem) | Done | `reports/manuscript.md` §1, `PROTOCOL.md` §1 |
| **Data Sources & Eligibility** (5 hospitals, PhysioNet versions, QA exclusions) | Done | `reports/phase1_report.md` §1, §4; `reports/tables/table1_cohorts.md`; `reports/tables/table1_cohorts_qa_valid.md`; `reports/tables/corrupt_headers_excluded.md`; `reports/tables/ningbo_qa_exclusion_sensitivity.md` |
| **Participants & Cohort Characteristics** (Table 1 with SMDs, missingness, top-coding) | Done | `reports/tables/table1_cohorts.md`, `reports/tables/table1_cohorts_qa_valid.md` |
| **Outcome Definitions** (SNOMED-CT / SCP-ECG mappings, zero-likelihood rhythms, IRBBB/ILBBB exclusion, Ningbo AF masking, Chapman LAFB/LPFB forensic audit) | Done | `src/ecg_shift/cohort/labels.py`, `reports/phase0_audit.md` §5, `reports/phase2_report.md` §3 Finding 2 |
| **Predictors & Signal Processing** (strict `sig_name` selection, physical `mV`, 8 independent leads, `250 Hz` `resample_poly`, zero per-record z-scoring, signal QA) | Done | `src/ecg_shift/data/wfdb_io.py`, `PROTOCOL.md` §2, `reports/phase0_audit.md` §2 to 3 |
| **Sample Size & Label Budget Accounting** (exact `N in {0, 256, 1024, pool}`, `LabelBudgetLedger`, zero hidden validation leakage) | Done | `src/ecg_shift/training/calibration.py`, `PROTOCOL.md` §4, `reports/tables/phase3_replicates.md`, `reports/tables/phase4_g12ec_replicates.md` |
| **Model Development & Adaptation Ladder (`L0` to `L5`)** (clean-room MIT `XResNet1D101`, `InceptionTime1D`, `ECG-JEPA`, BCTS, Linear, Two-Arm LoRA + `fp32` merge check, Full FT) | Done | `src/ecg_shift/models/`, `src/ecg_shift/training/adaptation.py`, `configs/frozen_g12ec.yaml` |
| **Pre-Registration & Single-Pass External Validation** (`G12EC` locked behind SHA-256 Gate 2, immutable audit receipt, zero re-tuning) | Done | `PROTOCOL.md`, `configs/frozen_g12ec_lock.json`, `reports/tables/phase4_g12ec_audit_receipt.json`, `reports/tables/phase4_g12ec_audit_receipt_v2.json` |
| **Performance Measures (Discrimination & Calibration)** (Macro/Per-class AUROC, AUPRC, Brier, ECE, ACE, Van Calster CITL & Calibration Slope) | Done | `src/ecg_shift/evaluation/metrics.py`, `reports/tables/phase4_g12ec_ladder_summary.md`, `reports/tables/phase4_g12ec_per_class.md` |
| **Clinical Utility & Operating Points** (Vickers & Elkin Decision Curve Analysis, Sens/Spec/PPV/NPV/F1, `Sens@Spec95`, multi-label alert burden) | Done | `src/ecg_shift/evaluation/clinical.py`, `reports/tables/clinical_operating_points.md`, `reports/tables/clinical_decision_curves.md`, `reports/tables/clinical_alert_burden.md`, `reports/figures/g12ec_decision_curves.png` |
| **Fairness & Subgroup Evaluation** (Sex and age-band `<50`, `50 to 69`, `>=70` discrimination and calibration + adult `age >= 18` & `has_rhythm_label` slices) | Done | `reports/tables/demographic_subgroup_fairness.md`, `reports/figures/g12ec_subgroup_fairness.png`, `reports/tables/phase4_g12ec_age18_sensitivity.md`, `reports/tables/phase4_g12ec_rhythm_slice_sensitivity.md` |
| **Statistical Inference & Multiplicity** (Cohort-consistent paired cluster bootstrap, primary `H1` to `H4` Holm-Bonferroni separated strictly from exploratory tests, margin-based NI p-value) | Done | `reports/tables/g12ec_primary_preregistered_hypotheses.md`, `reports/tables/g12ec_exploratory_comparisons.md` |
| **Limitations & Transparency** (`SSL-seen` vs `SSL-unseen` exposure, synthetic `patient_id = rec_name` where upstream IDs are absent, conditional bootstrap variance, non-clinical disclaimer) | Done | `reports/manuscript.md` §5 (Limitations), `docs/model_cards/source_checkpoints_model_card.md` |
| **Open Science, Code & License Provenance** (MIT code, CC BY 4.0 weights, ODbL `MIMIC-IV-ECG` isolation, zero GPL-3.0, Model Cards, `CITATION.cff`, CI) | Done | `LICENSE`, `CITATION.cff`, `.github/workflows/ci.yml`, `docs/model_cards/source_checkpoints_model_card.md`, `README.md` |
