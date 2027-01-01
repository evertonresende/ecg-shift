Cover Letter — Artificial Intelligence in Medicine (Elsevier)

Date: January 1, 2027
To: Editor-in-Chief, Artificial Intelligence in Medicine (Elsevier)
From: Éverton Resende (Independent Researcher, São Paulo, SP, Brazil; ORCID: https://orcid.org/0009-0004-6280-6752; contato@evertonresende.com)

Subject: Original Research Submission — Characterizing Label-Policy and Acquisition Shifts in Cross-Hospital 12-Lead Electrocardiography Under Strict Label-Budgeted Adaptation

Dear Editor-in-Chief,

Please consider our original research manuscript, "Characterizing Label-Policy and Acquisition Shifts in Cross-Hospital 12-Lead Electrocardiography Under Strict Label-Budgeted Adaptation," for publication in Artificial Intelligence in Medicine.

Although deep learning models and self-supervised foundation models for 12-lead electrocardiography (ECG) routinely exceed 0.95 AUROC internally, cross-hospital deployment frequently fails in ways that AUROC-centric benchmarks obscure. Existing studies typically conflate hardware acquisition shift, institutional label-policy divergence, and hidden target validation leakage in few-shot domain adaptation.

In this work, we audit 82,293 clinical 12-lead ECGs across five PhysioNet cohorts spanning three continents (PTB-XL, Chapman-Shaoxing, Ningbo, G12EC, and non-training MIMIC-IV-ECG) and make four contributions directly aligned with the clinical AI scope of Artificial Intelligence in Medicine:

1. Forensic characterization of label-policy and acquisition shifts: Objective wfdb.processing.xqrs heart-rate auditing (validated on 4,995 MIMIC-IV-ECG subjects, Spearman rho = 0.9806) reveals a ~7 bpm difference in median labeled Sinus Bradycardia (SB) heart rate (PTB-XL median 48.5 bpm with 16.3% of NSR below 60 bpm, aligned with the 2018 ACC/AHA/HRS <50 bpm guideline, vs. 55.8–55.9 bpm and 0.84%–1.24% sub-60 bpm NSR in China), with 93.6% (G12EC, replicate 0) to 96.0% (Chapman-Shaoxing) of zero-shot SB false negatives falling inside 50–60 bpm despite 0.972–0.992 cohort-mean external SB AUROC, and SB contributing 53.1% of G12EC zero-shot ECE alongside multi-class prior shifts. We further document and handle upstream PhysioNet SNOMED-CT and structural discrepancies (LAFB/LPFB collapse into LBBB in Chapman-Shaoxing, AF collapse into AFL in Ningbo, non-canonical lead ordering storing aVF before aVL in 100% of audited MIMIC-IV-ECG records, and G12EC off-by-one RECORDS indexes).

2. Cryptographically locked external validation (G12EC): All four primary hypotheses were confirmed in a single pass on locked G12EC (n = 10,277 QA-valid; strictly unseen in upstream SSL pretraining weights) with zero hidden target validation splits and transparent disclosure of post-freeze analytical refinements (L2 BCTS at N = 256 cut |CITL| 4.2-fold, p_holm <= 0.0040; source-initialized L4 Arm S LoRA beat backbone-direct Arm B by +0.0719 AUROC at N = 256, p_holm <= 0.0040, and was non-inferior to 85.4M-parameter L5 full fine-tuning at 0.52% of encoder weights, delta = +0.0048, p_holm <= 0.0024).

3. Clinical utility and fairness reporting aligned with TRIPOD+AI (official 27-item checklist): Exploratory Decision Curve Analysis demonstrates that uncalibrated zero-shot ECG transfer yields strictly lower Net Benefit than Treat-All on SB at low confirmatory-review thresholds (p_t = 0.05: 0.0777 vs. 0.1189), immediately restored by 7-parameter BCTS (0.1419) and reaching the highest point estimate under L4 Arm S (0.1597, with overlapping 95% CIs relative to L3 and L5), alongside sex and age-band fairness audits, G12EC rhythm-slice sensitivity analysis, and Fair L5 / 3-seed extensions.

4. Full open-science reproducibility and clean licensing: MIT-licensed code (https://github.com/evertonresende/ecg-shift, Zenodo DOI 10.5281/zenodo.25852878), six verified CC BY 4.0 .safetensors checkpoints openly hosted on Hugging Face (https://huggingface.co/evertonresende/ecg-shift, strictly isolated from ODbL MIMIC-IV-ECG and preserving upstream MIT attribution for ECG-JEPA, with automated one-click non-clinical acknowledgment), and a complete 27-item TRIPOD+AI Supplementary Material package accompany the manuscript.

Editorial Declarations and Publishing Model

- Publishing Model: As an unfunded independent researcher, I am submitting under Artificial Intelligence in Medicine's Subscription (traditional, no article processing charge) publishing model. Consistent with Elsevier's sharing policy, a preprint version is being posted on medRxiv (DOI to be inserted upon medRxiv clearance), while code and weights remain openly archived under MIT and CC BY 4.0 licenses.
- Originality and Exclusivity: This manuscript is original, has not been published previously in any peer-reviewed journal, and is not under consideration elsewhere.
- Ethics and Declarations: This study analyzes exclusively public, fully de-identified PhysioNet databases (no new human subjects, no patient/public involvement, and no individual ages >89 years disclosed); it is therefore exempt from additional IRB review. The author declares no external funding and no competing financial or non-financial interests within the past 36 months. Generative AI assistants (Google Gemini and Anthropic Claude) were used for coding and data-analysis scripting, unit test scaffolding, drafting and editing manuscript prose, and document formatting under continuous author direction, execution, verification, and full responsibility, as formally declared in the manuscript.
- Reporting Checklist: A complete 27-item TRIPOD+AI reporting checklist and cryptographic provenance appendix are uploaded as Supplementary Material.

Thank you for your time and consideration.

Sincerely,

Éverton Resende
Independent Researcher, São Paulo, SP, Brazil
ORCID: https://orcid.org/0009-0004-6280-6752
Email: contato@evertonresende.com
