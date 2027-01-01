// Publication-grade submission manuscript for medRxiv & Artificial Intelligence in Medicine (Elsevier)
// Compile from repo root via:
//   uv run --no-project --with typst python -c 'import typst; typst.compile("submission/manuscript_submission.typ", output="submission/ecg_shift_manuscript.pdf", root=".")'

#let accent = rgb("#1B365D")
#let muted = rgb("#4A5568")
#let rule_gray = rgb("#CBD5E0")
#let soft_bg = rgb("#F7FAFC")
#let warn_bg = rgb("#FFFBEB")
#let warn_border = rgb("#B7791F")

#set document(
  title: "Characterizing Label-Policy and Acquisition Shifts in Cross-Hospital 12-Lead Electrocardiography Under Strict Label-Budgeted Adaptation",
  author: "Éverton Resende",
  keywords: (
    "12-lead electrocardiography",
    "cross-hospital distribution shift",
    "label-policy shift",
    "probability calibration",
    "decision curve analysis",
    "parameter-efficient fine-tuning",
  ),
)

#set page(
  paper: "a4",
  margin: (top: 2.1cm, bottom: 2.1cm, left: 2.0cm, right: 2.0cm),
  header: context {
    if counter(page).get().first() > 1 [
      #set text(font: "DejaVu Sans", size: 7.5pt, fill: muted)
      #grid(
        columns: (1fr, auto),
        align: (left, right),
        [Resende (2027) — Label-Policy and Acquisition Shifts in Cross-Hospital 12-Lead ECG],
        [Preprint — Research Benchmark],
      )
      #v(-0.45em)
      #line(length: 100%, stroke: 0.4pt + rule_gray)
    ]
  },
  footer: context {
    set text(font: "DejaVu Sans", size: 7.5pt, fill: muted)
    line(length: 100%, stroke: 0.4pt + rule_gray)
    v(-0.4em)
    grid(
      columns: (1fr, auto),
      align: (left, right),
      [Not a medical device; for research and engineering benchmarking only.],
      [Page #counter(page).display("1 of 1", both: true)],
    )
  },
)

#set text(font: "Libertinus Serif", size: 10pt, lang: "en", fill: rgb("#1A202C"))
#set par(leading: 0.62em, justify: true, spacing: 0.78em)
#set heading(numbering: none)

#show heading.where(level: 1): it => {
  v(1.0em, weak: true)
  set text(font: "DejaVu Sans", size: 11.2pt, weight: "bold", fill: accent)
  block(breakable: false, [
    #it.body
    #v(-0.45em)
    #line(length: 100%, stroke: 0.6pt + rule_gray)
  ])
  v(0.35em, weak: true)
}

#show heading.where(level: 2): it => {
  v(0.85em, weak: true)
  set text(font: "DejaVu Sans", size: 9.8pt, weight: "bold", fill: rgb("#2D3748"))
  set par(leading: 0.52em, justify: false)
  block(breakable: false, below: 0.55em, it.body)
}

#show link: set text(fill: rgb("#1E4E8C"))

#show figure.where(kind: table): set figure.caption(position: top)
#show figure.caption: it => {
  set text(font: "DejaVu Sans", size: 8.2pt, fill: rgb("#2D3748"))
  set par(leading: 0.55em, justify: true)
  block(width: 100%, [
    #strong(it.supplement + " " + context it.counter.display(it.numbering) + ".") #it.body
  ])
}

#let booktable(columns: (), align: auto, header: (), rows: (), text_size: 7.4pt, pad_x: 4pt, pad_y: 3.5pt) = {
  set text(font: "DejaVu Sans", size: text_size)
  set par(leading: 0.45em, justify: false)
  table(
    columns: columns,
    align: align,
    inset: (x: pad_x, y: pad_y),
    stroke: (x, y) => (
      top: if y == 0 { 1.1pt + accent } else if y == 1 { 0.6pt + accent } else { 0.25pt + rgb("#E2E8F0") },
      bottom: 0.25pt + rgb("#E2E8F0"),
      left: none,
      right: none,
    ),
    fill: (x, y) => if y == 0 { rgb("#EDF2F7") } else if calc.odd(y) { white } else { soft_bg },
    table.header(..header.map(h => strong(h))),
    ..rows.flatten(),
    table.hline(stroke: 1.1pt + accent),
  )
}

// =========================================================================
// TITLE PAGE HEADER & ABSTRACT
// =========================================================================

#align(left)[
  #text(font: "DejaVu Sans", size: 8pt, weight: "bold", fill: accent, tracking: 0.08em)[
    ORIGINAL RESEARCH ARTICLE · CLINICAL ARTIFICIAL INTELLIGENCE BENCHMARK
  ]
  #v(0.3em)
  #text(font: "DejaVu Sans", size: 15.2pt, weight: "bold", fill: rgb("#0F172A"))[
    Characterizing Label-Policy and Acquisition Shifts in Cross-Hospital 12-Lead Electrocardiography Under Strict Label-Budgeted Adaptation
  ]
  #v(0.6em)
  #text(size: 11pt, weight: "bold")[Éverton Resende#super[1,∗]]
  #v(0.2em)
  #text(size: 8.5pt, fill: muted)[
    #super[1] Independent Researcher, São Paulo, SP, Brazil \
    #super[∗] Correspondence: #link("mailto:contato@evertonresende.com")[contato\@evertonresende.com] · ORCID: #link("https://orcid.org/0009-0004-6280-6752")[0009-0004-6280-6752] \
    Code: #link("https://github.com/evertonresende/ecg-shift")[github.com/evertonresende/ecg-shift] · Archive: #link("https://doi.org/10.5281/zenodo.25852878")[doi:10.5281/zenodo.25852878] · Weights: #link("https://huggingface.co/evertonresende/ecg-shift")[hf.co/evertonresende/ecg-shift]
  ]
]

#v(0.5em)

#block(
  width: 100%,
  fill: warn_bg,
  stroke: (left: 2.5pt + warn_border, rest: 0.4pt + rgb("#ECC94B")),
  inset: (x: 9pt, y: 6pt),
  radius: 2pt,
)[
  #set text(font: "DejaVu Sans", size: 7.9pt, fill: rgb("#744210"))
  #strong[Non-Clinical Research Notice:] `ecg-shift` is a research and engineering benchmark only. Neither the models nor the calibration procedures described herein constitute a medical device, and they must not be used for clinical diagnosis, automated triage, or patient care.
]

#v(0.5em)

#block(
  width: 100%,
  fill: soft_bg,
  stroke: 0.5pt + rule_gray,
  inset: (x: 11pt, y: 9pt),
  radius: 2pt,
)[
  #text(font: "DejaVu Sans", size: 9.5pt, weight: "bold", fill: accent)[Abstract]
  #v(0.35em)
  #set text(size: 9.4pt)
  #set par(leading: 0.56em, spacing: 0.55em)

  *Background:* Deep learning for 12-lead electrocardiography (ECG) achieves strong internal discrimination yet degrades across hospitals. Acquisition versus institutional label-policy shift remains poorly quantified, and adaptation studies often leak uncounted validation labels.

  *Methods:* We audited 82,293 12-lead ECGs across five PhysioNet cohorts: PTB-XL (Germany, _n_=21,799, source), Chapman-Shaoxing (_n_=10,246) and Ningbo (_n_=34,904, China), locked G12EC (US, _n_=10,344, self-supervised-unseen weights), and non-training MIMIC-IV-ECG (_n_=5,000, ODbL-isolated). Models ingest eight named leads (I, II, V1–V6, mV, 250 Hz). We evaluated L0 zero-shot, L1 EM/AdaBN, L2 7-parameter bias-corrected temperature scaling (BCTS), L3 linear probe, L4 two-arm LoRA, and L5 full fine-tuning across _N_={0, 256, 1024, pool} without hidden validation splits.

  *Results:* Miscalibration accompanied high external ranking (cohort-mean Sinus Bradycardia [SB] AUROC 0.972–0.992). QRS auditing (MIMIC-IV-ECG _ρ_=0.9806) revealed a \~7 bpm median labeled SB heart-rate shift (48.5 vs. 55.8–55.9 bpm; 16.3% PTB-XL NSR \<60 bpm); 93.6% (G12EC, replicate 0) to 96.0% (Chapman-Shaoxing) of zero-shot SB misses fell inside 50–60 bpm, and SB contributed 53.1% of G12EC zero-shot ECE alongside multi-class prior shifts. On locked G12EC (_n_=10,277), all four hypotheses held (Holm-Bonferroni): BCTS (_N_=256) cut #box[|CITL|] 4.2-fold (1.866 to 0.439, _p_≤0.004); source-initialized L4 beat backbone-direct LoRA (+0.0719 AUROC, _p_≤0.004) and was non-inferior to 85.4M-parameter L5 (+0.0048, _p_≤0.0024) at 0.52% weights. Exploratory zero-shot SB Net Benefit trailed Treat-All at _p_#sub[t]=0.05 (0.0777 vs. 0.1189), restored by BCTS (0.1419; L4 0.1597, overlapping L3/L5 CIs).

  *Conclusions:* Safe cross-hospital ECG transfer requires characterizing label-policy and acquisition shifts, auditing calibration and net utility, and prioritizing BCTS and parameter-efficient adaptation.

  #v(0.3em)
  #text(font: "DejaVu Sans", size: 8.2pt, fill: muted)[
    #strong[Keywords:] 12-lead electrocardiography; cross-hospital distribution shift; label-policy shift; probability calibration; decision curve analysis; parameter-efficient fine-tuning
  ]
]

// =========================================================================
// SECTION 1. INTRODUCTION
// =========================================================================

= 1. Introduction

Deep neural networks for 12-lead electrocardiography (ECG) interpretation routinely exceed 0.95 area under the receiver operating characteristic curve (AUROC) on internal test partitions from their source institution [2–5], yet external hospital validation repeatedly exposes severe probability miscalibration, silent channel-ordering mismatches, and unexpected per-class failure modes [8, 9]. Because high ranking metrics can coexist with systematically biased risk estimates [18, 24], AUROC-centric reporting obscures whether an externally deployed ECG classifier delivers positive clinical utility relative to default management strategies.

Existing cross-hospital ECG generalization and adaptation studies commonly conflate three distinct failure mechanisms:

1. *Acquisition and hardware shift:* regional powerline interference (50 Hz in Europe and China vs. 60 Hz in North America), hardware notch filters, analog-to-digital converter (ADC) quantization gain (200 vs. 1,000 ADU/mV), upper passband cutoffs, and non-canonical lead ordering across clinical ECG carts.
2. *Institutional label-policy and taxonomy shift:* divergent diagnostic criteria across hospitals—most notably whether Sinus Bradycardia (SB) is annotated at the textbook < 60 bpm cutoff or closer to the < 50 bpm clinically significant bradycardia threshold emphasized by the 2018 ACC/AHA/HRS guideline [26]—alongside variable rhythm-label completeness, multi-class prevalence differences, and upstream SNOMED-CT mapping collapses [9].
3. *Unaccounted adaptation leakage:* few-shot domain adaptation evaluations that report a nominal target sample size _N_ while selecting hyperparameters, early-stopping checkpoints, calibration temperatures, or classification thresholds on separate uncounted target validation splits.

To characterize these mechanisms rigorously without claiming an interventional spectral ablation, we present `ecg-shift` [32], an open MIT / CC BY 4.0 research benchmark built around three pillars: (i) forensic multi-hospital demographic, spectral, physiological, and taxonomy auditing across 82,293 12-lead ECGs from five PhysioNet cohorts [1, 4, 6–10]; (ii) a strictly label-accounted adaptation ladder (L0 to L5) audited by `LabelBudgetLedger` and validated via a cryptographically locked, single-pass external evaluation on G12EC (strictly unseen during upstream self-supervised pretraining) [8, 30]; and (iii) TRIPOD+AI [27] clinical utility (Vickers & Elkin Decision Curve Analysis [24], operating points, multi-label alert burden) and demographic subgroup fairness audits. A complementary standalone engineering study validating bit-exact `wfdb` v7 lossless FLAC format 516 archival storage (`MIT-LCP/wfdb-python#1090`, released in `wfdb 7.1.0`) is documented separately in the repository.

// =========================================================================
// SECTION 2. RELATED WORK
// =========================================================================

= 2. Related Work

== 2.1 Large-Scale 12-Lead ECG Datasets and Heterogeneity Audits

Public PhysioNet repositories [1] transformed automated ECG research by releasing standardized multi-lead waveform databases, including PTB-XL (Germany, 21,799 records with structured SCP-ECG statements and patient-stratified folds) [4, 28], Chapman-Shaoxing and Ningbo (45,152 records in China with SNOMED-CT codes) [6, 7, 29], the PhysioNet/Computing in Cardiology Challenge 2020/2021 collections including the Georgia 12-Lead ECG Database (G12EC, United States) [8, 30], and MIMIC-IV-ECG (United States, 800,035 records under ODbL v1.0) [10]. Benchmarking on PTB-XL established strong convolutional baselines such as XResNet1D101 and InceptionTime [5, 16, 17], while Ribeiro et al. [3] and Hannun et al. [2] demonstrated cardiologist-level single-system discrimination on large proprietary cohorts. Crucially, Reyna et al. [9] highlighted that pooling heterogeneous ECG cohorts introduces severe cross-hospital label-schema and population discrepancies. However, prior multi-cohort studies largely treated cross-site degradation as a monolithic distribution shift rather than quantifying objective physiological heart-rate distributions, per-class calibration decompositions, and forensic SNOMED-CT mapping defects alongside hardware spectral signatures.

== 2.2 Self-Supervised ECG Foundation Models and Cross-Hospital Generalization

Self-supervised learning (SSL) has rapidly emerged as a central paradigm for 12-lead ECG representation learning, progressing from contrastive representation learning [11] to large-scale masked and predictive ECG foundation models including ECG-FM (McKeen et al., _JAMIA Open_ 2025) [13] and ECG-JEPA (Kim, _Neural Networks_ 2027) [12], a Vision Transformer trained with a joint-embedding predictive objective on `ecg-arrhythmia` and CODE-15%. Recently, Al-Masud et al. (_ICLR_ 2026) [14] provided a comprehensive reality check across 26 clinical tasks and 12 datasets, finding that while select foundation models consistently outperformed supervised baselines on adult ECG interpretation with 3.3×–9× label-efficiency gains, a compact structured state-space model (`ECG-CPC`) dominated five of seven task categories and substantial gaps persisted in cardiac structure, outcome prediction, and patient characterization. Complementary domain generalization approaches have sought site-invariant convolutional representations [15]. Yet two methodological gaps remain under-addressed in ECG foundation model evaluations: (1) explicit disclosure and isolation of *SSL pretraining exposure* (distinguishing cohorts seen unlabeled during upstream SSL pretraining, such as Chapman-Shaoxing and Ningbo for ECG-JEPA, from hospitals excluded from SSL pretraining weights such as G12EC), and (2) measuring whether frozen foundation model embeddings remain linearly separable by recording site.

== 2.3 Calibration Under Label Shift, Parameter-Efficient Adaptation, and Clinical Utility

Modern deep neural networks exhibit systematic miscalibration even in-domain [19], and Van Calster et al. [18] established that probability calibration—summarized by calibration-in-the-large (CITL) and calibration slope—is essential for safe clinical risk prediction. When class priors shift across deployment sites without changing class-conditional signal distributions, label-free Expectation-Maximization (Saerens EM) [20] adjusts posteriors analytically, while Adaptive Batch Normalization (AdaBN) [21] updates feature statistics on unlabeled target batches. Under combined miscalibration and shift, Alexandari et al. [22] showed that Bias-Corrected Temperature Scaling (BCTS) provides a strong low-parameter baseline. In higher-label regimes, Low-Rank Adaptation (LoRA) [23] enables parameter-efficient Transformer adaptation without inference latency overhead after weight merging. Finally, Vickers & Elkin [24] introduced Decision Curve Analysis (DCA) to translate discrimination and calibration into clinical Net Benefit across decision thresholds, and the TRIPOD+AI guideline [27] codifies transparent external validation, subgroup fairness, and reporting compliance. `ecg-shift` integrates these threads into a unified, strictly label-accounted adaptation ladder (L0–L5) evaluated under cryptographic pre-registration on G12EC.

// =========================================================================
// SECTION 3. METHODS
// =========================================================================

= 3. Methods

== 3.1 Study Design, Ethical Oversight, and Licensing Isolation

This study is a secondary, retrospective benchmark analysis of five publicly available, fully de-identified PhysioNet 12-lead ECG datasets [1]. No new patients were enrolled, no protected health information was accessed, no patients or members of the public were involved in study design or conduct (TRIPOD+AI Item 19), and no individual ages above 89 years are disclosed (Table 1 reports aggregate age ≥ 90 top-coded counts and cohort medians/IQRs only). Accordingly, institutional review board (IRB) approval and informed consent were not required beyond the ethical approvals obtained by the original dataset custodians.

No prospective a priori sample-size or statistical-power calculation was performed; instead, all available QA-valid records across the four labeled PhysioNet cohorts (75,634 records) plus a deterministic 5,000-subject MIMIC-IV-ECG diagnostic sample were included (80,634 QA-valid of 82,293 audited headers; @tbl-cohorts), with estimation precision quantified via cluster bootstrap 95% confidence intervals. All cohorts were processed under strict methodological and licensing isolation:

- *Source (PTB-XL 1.0.3, Germany, CC BY 4.0) [4, 28]:* 21,799 records (21,798 QA-valid; 1 excluded for flat lead V5), partitioned by authoritative patient-stratified folds into train (folds 1–8, _n_ = 17,417), validation (fold 9, _n_ = 2,183), and internal test (fold 10, _n_ = 2,198). Rhythm SCP-ECG codes (`AFIB`, `SBRAD`, `STACH`, `SR`) are parsed strictly by key presence (never filtering `likelihood > 0`, because PTB-XL encodes rhythm statements with `likelihood = 0.0`).
- *Primary development target (Chapman-Shaoxing, China, `ecg-arrhythmia 1.0.0`, `JS00001..JS10646`, CC BY 4.0) [6, 29]:* 10,246 valid headers (10,231 QA-valid; 15 excluded), all six primary classes valid. Explicitly flagged as *SSL-seen* during upstream ECG-JEPA pretraining [12].
- *Label-policy diagnostic cohort (Ningbo, China, `ecg-arrhythmia 1.0.0`, `JS10647..JS45551`, CC BY 4.0) [7, 29]:* 34,904 valid headers (33,328 QA-valid; 1,576 [4.52%] excluded due to flat/zero or non-finite precordial leads—predominantly pediatric limb-only recordings: median age 12.0 years, 56.5% < 18, 44.7% STach). Because Ningbo records 0 raw AF (`164889003`) and 7,615 raw AFL (`164890007`; 7,521 [22.6%] QA-valid), AF is strictly masked (`mask_AF = 0`) and evaluated via composite `af_or_afl`. *SSL-seen* for ECG-JEPA.
- *Cryptographically locked external test (G12EC, United States, `challenge-2021 1.0.3`, CC BY 4.0) [8, 30]:* 10,344 headers recovered via authoritative `g1/`–`g11/` directory indexes (10,277 QA-valid; 67 excluded). Never touched in `ecg-shift` for hyperparameter selection, early stopping, or calibration choices. Strictly *unseen during upstream SSL pretraining weights* (`multiblock_epoch100.pth`, pretrained on `ecg-arrhythmia 1.0.0` and CODE-15%); however, because Kim [12] evaluated G12EC as a labeled downstream benchmark in the original ECG-JEPA publication, indirect architectural-design exposure in upstream literature cannot be ruled out and is mitigated by parallel confirmation on 100% independently designed, SSL-unseen CNNs (XResNet1D101, InceptionTime1D).
- *Non-training diagnostic cohort (MIMIC-IV-ECG 1.0, United States, ODbL v1.0) [10]:* Deterministic 5,000-subject subset (`seed = 42`, earliest study per unique `subject_id`; 5,000 QA-valid). Strictly excluded from model training, tuning, calibration, and released weights to preserve 100% CC BY 4.0 weight provenance (with upstream MIT attribution for ECG-JEPA); used exclusively for `xqrs` heart-rate validation, Welch spectral diagnostics, frozen site probing, and Track B storage benchmarking.

#figure(
  kind: table,
  caption: [Multi-hospital QA-valid cohort characteristics, label prevalences, licensing, and self-supervised pretraining exposure (_n_ = 80,634 QA-valid of 82,293 audited records).],
  block(breakable: false)[
    #booktable(
      columns: (2.35fr, 1.3fr, 1.45fr, 1.4fr, 1.4fr, 1.35fr),
      align: (left, left, left, left, left, left),
      text_size: 7.2pt,
      header: (
        [Characteristic],
        [PTB-XL (DE)],
        [Chapman (CN)],
        [Ningbo (CN)],
        [G12EC (US)],
        [MIMIC-IV (US)],
      ),
      rows: (
        ([Role in `ecg-shift`], [Source], [Dev target], [Policy diagnostic], [Locked external], [Non-training]),
        ([License], [CC BY 4.0], [CC BY 4.0], [CC BY 4.0], [CC BY 4.0], [*ODbL v1.0*]),
        ([SSL (`ECG-JEPA`)], [Unseen], [*SSL-seen*], [*SSL-seen*], [*SSL-unseen*#super[†]], [Excluded]),
        ([Raw / QA-Valid (_n_)], [21,799 / 21,798], [10,246 / 10,231], [34,904 / 33,328], [10,344 / 10,277], [5,000 / 5,000]),
        ([Age, med [IQR] (yr)], [62.0 [50, 72]], [62.0 [50, 72]], [62.0 [49, 73]], [62.0 [51, 72]], [—]),
        ([Sex, Male (_n_, %)], [11,354 (52.1%)], [5,725 (56.0%)], [18,854 (56.6%)], [5,512 (53.6%)], [—]),
        ([Age ≥ 90 (_n_, %)], [293 (1.3%)], [0 (0.0%)], [0 (0.0%)], [0 (0.0%)], [—]),
        ([AF (_n_, %)], [1,514 (6.9%)], [1,780 (17.4%)], [Masked (0 raw)], [565 (5.5%)], [—]),
        ([SB (_n_, %)], [636 (2.9%)], [3,889 (38.0%)], [12,582 (37.8%)], [1,666 (16.2%)], [—]),
        ([STach (_n_, %)], [826 (3.8%)], [1,563 (15.3%)], [4,983 (15.0%)], [1,258 (12.2%)], [—]),
        ([1AVB (_n_, %)], [793 (3.6%)], [247 (2.4%)], [877 (2.6%)], [766 (7.5%)], [—]),
        ([LBBB (_n_, %)], [536 (2.5%)], [205 (2.0%)#super[∗]], [244 (0.7%)], [231 (2.2%)], [—]),
        ([RBBB (_n_, %)], [541 (2.5%)], [453 (4.4%)], [1,277 (3.8%)], [551 (5.4%)], [—]),
        ([NSR (_n_, %)], [16,748 (76.8%)], [1,825 (17.8%)], [6,077 (18.2%)], [1,732 (16.9%)], [—]),
        ([AFL (_n_, %)], [73 (0.3%)], [438 (4.3%)], [7,521 (22.6%)], [186 (1.8%)], [—]),
        ([`has_rhythm_label`], [21,029 (96.5%)], [10,231 (100.0%)], [33,273 (99.8%)], [5,760 (56.0%)], [—]),
      ),
    )
    #v(0.25em)
    #text(font: "DejaVu Sans", size: 6.9pt, fill: muted)[
      #super[∗]In Chapman-Shaoxing, 34/205 (16.6%) LBBB records carry physiologically impossible LBBB+RBBB co-labels due to upstream SNOMED-CT collapse of LAFB/LPFB onto `164909002` (vs. 0.0% in PTB-XL, Ningbo, and G12EC). #super[†]G12EC was excluded from ECG-JEPA SSL pretraining weights, though evaluated as a labeled downstream benchmark in Kim [12] (Section 6). Sex is unknown in 22 (0.1%) QA-valid Ningbo records; age is missing in 132 records total across Ningbo and G12EC. Full pairwise SMDs are archived in `reports/tables/table1_cohorts_qa_valid.md`.
    ]
  ]
) <tbl-cohorts>

== 3.2 Canonical Waveform Standardization and Upstream Forensic Auditing

Every waveform is read via `wfdb` v7 (Python package [31], `v7.1.0` release incorporating PR `#1090`; `wfdb.read_record(..., layout="uniform")`), reordered strictly by normalized channel name (`sig_name`, never numeric index), asserted to carry physical units mV without per-record z-scoring, resampled from 500 Hz to 250 Hz (2,500 samples = 10 s) using polyphase anti-aliasing (`scipy.signal.resample_poly(..., padtype="line")`), and screened for finite non-flat signals (`std > 1e-6 mV`) across all eight independent leads (`I, II, V1, V2, V3, V4, V5, V6`). Six primary multi-label targets are evaluated: Atrial Fibrillation (AF), Sinus Bradycardia (SB), Sinus Tachycardia (STach), First-Degree Atrioventricular Block (1AVB), Left Bundle Branch Block (LBBB), and Right Bundle Branch Block (RBBB), explicitly excluding incomplete bundle branch blocks (IRBBB, ILBBB) from complete RBBB/LBBB. Natural cohort class prevalences were retained without synthetic oversampling (`BCEWithLogitsLoss`; calibration and prior adaptation handled by L1–L5).

Automated ingestion auditing identified five concrete upstream PhysioNet structural discrepancies handled programmatically: (1) non-canonical lead ordering storing `aVF` before `aVL` in *5,000 / 5,000 (100.0%)* audited MIMIC-IV-ECG records (accurate `sig_name` metadata, but silently misaligned by index-based loaders); (2) uppercase `AVR`/`AVL`/`AVF` lead aliases in PTB-XL; (3) two malformed `.hea` headers missing line breaks in `ecg-arrhythmia 1.0.0` (`JS01052.hea`, `JS23074.hea`); (4) off-by-one `RECORDS` boundary stems across `g1/`–`g11/` in G12EC; and (5) upstream mapping of `LFBBB` (LAFB) and `LBBBB` (LPFB) onto complete LBBB (`164909002`) in `ecg-arrhythmia 1.0.0/ConditionNames_SNOMED-CT.csv`.

To characterize spectral vs. physiological shifts, we computed 12-lead Welch power spectral densities (500 Hz, _n_ = 2,293 QA-clean records across all five cohorts), trained a 5-fold stratified logistic regression site probe on frozen embeddings across the four non-locked cohorts (_n_ = 4,000; 1,000 QA-valid ECGs each from PTB-XL, Chapman-Shaoxing, Ningbo, and MIMIC-IV-ECG, excluding G12EC to preserve lock isolation), and validated an objective Lead II `wfdb.processing.xqrs` median-RR heart-rate estimator against machine `rr_interval` across 4,995 paired MIMIC-IV-ECG subjects before applying it to deterministic 4,000-record samples of PTB-XL, Chapman-Shaoxing, and Ningbo (and to the _n_ = 5,139 replicate-0 evaluation split of locked G12EC for post-unseal HR-zone decomposition).

== 3.3 MIT Model Implementations and Strictly Label-Accounted Adaptation Ladder

All model code in `ecg-shift` is MIT-licensed with zero GPL-3.0 code: *XResNet1D101* (clean-room 1D adaptation of the XResNet architecture [5, 16]; 33.0M parameters in our 8-lead 1D configuration, 100% SSL-unseen across all target cohorts), *InceptionTime1D* (clean-room 0.92M-parameter multi-scale 1D CNN [17], 100% SSL-unseen, evaluated across three seeds in Section 4.5), and *ECG-JEPA* (85.4M-parameter ViT encoder [12], MIT re-implementation of `sehunfromdaegu/ECG_JEPA` commit `d937ad2c` excluding upstream GPL-derived utilities, verified to `0.00e+00` numerical parity against upstream using pinned `multiblock_epoch100.pth`, SHA-256 `61334869f905a7d6de32bc573c60024eaf6efba7c35c0e45fc2ea7d52b6ff66e`).

For every target cohort, deterministic 50/50 adaptation-pool / evaluation-holdout splits (`generate_paired_target_draws`, `seed = 42`, natural site prevalence) use *_K_ = 5 / 5 / 3* paired replicates (_N_ = 256 / 1,024 / pool) on Chapman-Shaoxing and G12EC, and *_K_ = 3 / 3 / 1* on Ningbo (due to its 33,328-record size). Target-label consumption is tracked via `LabelBudgetLedger` with zero hidden target validation splits:

- *L0 (_N_ = 0):* untouched PTB-XL source model evaluated zero-shot.
- *L1 (_N_ = 0):* inductive Saerens EM prior shift [20] and (for CNNs) AdaBN [21], fit strictly on the disjoint unlabeled adaptation pool.
- *L2 (_N_ ∈ {256, 1024, pool}):* Bias-Corrected Temperature Scaling (BCTS) [22], fitting _C_ + 1 = 7 scalar parameters (one shared logit temperature _T_ plus six class biases, `l2_reg = 1e-4`) without altering within-class ranking.
- *L3 (_N_ ∈ {256, 1024, pool}):* linear classification head (4,614 trainable parameters on ECG-JEPA; 24,582 on XResNet1D101) re-trained on cached frozen source features.
- *L4 (_N_ ∈ {256, 1024, pool}):* two-arm LoRA [23] (_r_ = 8, _α_ = 16, dropout = 0.05, `target_modules = ["qkv", "proj"]`, 446,982 trainable parameters = 0.52% of encoder) comparing source-initialized *Arm S* (starting from PTB-XL-finetuned ECG-JEPA) vs. backbone-direct *Arm B* (starting from SSL `multiblock_epoch100.pth` with a fresh head), merged in `fp32` via `merge_and_unload(safe_merge=True)` with mandatory numerical parity check (≤ 10#super[−4]).
- *L5 (_N_ = pool):* full end-to-end fine-tuning of all weights (85.4M parameters on ECG-JEPA; 33.0M on XResNet1D101).

== 3.4 Gate 2 Pre-Registration, Post-Freeze Protocol Refinements, and Clinical Utility

Before any forward pass on G12EC, `PROTOCOL.md` and `configs/frozen_g12ec.yaml` were cryptographically hashed in `configs/frozen_g12ec_lock.json` and verified programmatically via `verify_g12ec_unlock_gate()`, committing to a single-pass execution with frozen Phase 3 hyperparameters. Primary endpoints are Macro-AUROC and Van Calster calibration (|CITL| and calibration slope) [18]; secondary endpoints include Macro-AUPRC, Brier score, uniform 15-bin ECE [19], and equal-mass 15-bin ACE.

Statistical inference uses cohort-consistent replicate-averaged paired cluster bootstrap (`seed = 42`) with step-down Holm-Bonferroni family-wise error rate (FWER) control [25]. Two post-freeze analytical/auditing refinements are disclosed explicitly (full hashes in Supplementary Section S3):

1. *Primary vs. exploratory family separation and bootstrap resolution:* `PROTOCOL.md` originally specified H1–H4 with _B_ = 1,000, step-down Holm-Bonferroni across superiority tests, and a one-sided 95% CI lower-bound test (> −0.010) for H4 non-inferiority; the initial single-pass script output (`phase4_g12ec_hypotheses_holm.csv`) computed 8 rows including `L4_vs_L3` (_N_ = 1,024) and `Jepa_vs_XR` (`pool`). During strictly read-only post-hoc reanalysis of the immutable saved prediction parquets (`scripts/reanalyze_saved_predictions.py`), those two extra comparisons were separated into an independent exploratory family, an exact margin-shifted −0.010 bootstrap non-inferiority _p_-value was incorporated into the 6-test primary family (`H1_em`, `H1_adabn`, `H2_bcts`, `H3_256`, `H3_1024`, `H4_pool_ni`), and _B_ = 2,500 was added as a resolution check. All primary verdicts are strictly invariant across both specifications: in the original 8-test _B_ = 1,000 table (`phase4_g12ec_hypotheses_holm.csv`), all five superiority tests reached the resolution floor _p_#sub[holm] = 0.014 and H4 passed (two-sided `ci_low = +0.0028 > −0.010`, _p_#sub[holm] uncomputed for H4), while the _B_ = 2,500 read-only reanalysis (`g12ec_primary_preregistered_hypotheses.csv`) confirmed H4 with one-sided 95% lower bound +0.0031 > −0.010 (_p_#sub[holm] ≤ 0.0024).
2. *Post-execution `LabelBudgetLedger` hardening on L5:* During the single-pass G12EC execution (`scripts/run_phase4_g12ec.py` at commit `6f28d7b`, SHA-256 `6ae5cf99...`), L5 Full FT trained strictly on the disjoint _N_ = pool adaptation split (`draw.adapt_ids`, zero holdout labels read) but instantiated `LabelBudgetLedger(budget_n=None)` without a runtime cap check. Commit `17d02bf` subsequently hardened that call to `budget_n=len(draw.adapt_ids)` (current SHA-256 `4ce094ea...`) without re-running G12EC.

Post-hoc exploratory evaluations—strictly separated into an independent Holm family and computed read-only from immutable saved prediction parquets (`phase4_g12ec_audit_receipt_v2.json`)—comprise Vickers & Elkin Decision Curve Analysis (DCA) Net Benefit [24], fixed-threshold (_p_ ≥ 0.5) sensitivity/specificity/PPV/NPV/F1 and multi-label alert burden (strictly inside budget _N_), label-rich 5-fold stratified out-of-fold (OOF) Sens\@Spec=95% and Spec\@Sens=90% ROC diagnostics explicitly flagged outside budget _N_, and sex/age-band (< 50, 50–69, ≥70) fairness with _B_ = 1,000 cluster bootstrap 95% CIs on smooth discrimination and utility metrics (and point estimates on nonnegative calibration functionals |CITL| and ECE to avoid upward Jensen bootstrap bias near zero).

// =========================================================================
// SECTION 4. RESULTS
// =========================================================================

= 4. Results

== 4.1 Spectral, Physiological, and Forensic Shift Diagnostics

1. *Acquisition signatures vary across all five sites and remain recoverable across the four probed sites in frozen embeddings:* Across _n_ = 2,293 QA-clean 500 Hz ECGs spanning all five cohorts (Supplementary Figure S1), Welch PSD exposes heterogeneous hardware and mains interference patterns: 50 Hz peaks (`ratio > 3`) appear in 23.60% of Chapman-Shaoxing and 18.84% of Ningbo (China, 50 Hz grid), but in only 6.20% of PTB-XL (Germany, 50 Hz grid)—lower than US G12EC (16.33% at 50 Hz, 27.67% at 60 Hz) and above MIMIC-IV-ECG (4.05% at 50 Hz, 8.50% at 60 Hz). In MIMIC-IV-ECG metadata (_n_ = 5,000), 81.2% (4,061) report a 60 Hz notch filter and 100% report 150 Hz upper bandwidth, aligning with the highest empirical Welch 60 Hz notch rate (10.32% below 0.25) and an 8.5× higher 150–250 Hz spectral floor (0.00102 vs. 0.00012 in PTB-XL, reflecting 200 vs. 1,000 ADU/mV quantization). In the 5-fold 4-hospital linear site probe (_n_ = 4,000, chance 25.0%), frozen self-supervised ECG-JEPA (SSL) encodes *more* hospital-origin separability (*68.3% accuracy, 0.8917 OvR AUROC*) than fine-tuned ECG-JEPA (FT) (*66.5%, 0.8824*) and supervised XResNet1D101 (*62.9%, 0.8471*). Because institutional diagnostic case-mix also differs sharply across sites (e.g., NSR 76.8% in PTB-XL vs. 17.8%–18.2% in Chapman/Ningbo) and no interventional spectral-harmonization ablation was performed, site-probe accuracy reflects a composite of acquisition signatures and clinical case-mix rather than pure hardware shift alone.
2. *Objective heart-rate evidence of a \~7 bpm SB label-policy shift (@fig-xqrs):* Validated against MIMIC-IV-ECG machine `rr_interval` (_n_ = 4,995 paired subjects), `wfdb.processing.xqrs` achieved Spearman _ρ_ = 0.9806 (Pearson _r_ = 0.9488, median absolute error 0.52 bpm, 96.12% within 5 bpm). Applying this validated estimator to 4,000-record samples per cohort reveals a \~7 bpm difference in median labeled SB heart rate: the PTB-XL annotation workflow assigns SB predominantly to deeper bradycardia (_n_ = 111 valid HR, median *48.5 bpm*, IQR 47.1–52.2 bpm, P90 57.3 bpm, 97.3% < 60 bpm—closely aligned with the < 50 bpm ACC/AHA/HRS threshold [26]), leaving *16.30%* of PTB-XL NSR records (_n_ = 3,099) below 60 bpm. Conversely, Chapman-Shaoxing (_n_ = 1,497, median *55.8 bpm*, IQR 52.9–57.7 bpm, P90 58.8 bpm) and Ningbo (_n_ = 1,513, median *55.9 bpm*, IQR 53.1–57.8 bpm, P90 58.8 bpm) enforce < 60 bpm tightly (0.84%–1.24% of NSR below 60 bpm), while STach aligns uniformly across sites (median 107.6–111.5 bpm, > 96% above 100 bpm). (Post-unseal `xqrs` auditing on locked G12EC replicate 0 similarly found 811/838 [96.8%] of labeled SB cases below 60 bpm, including 645 [77.0%] in 50–60 bpm; Section 4.3.) Taken together—especially the 16.30% vs. 0.84%–1.24% disparity in sub-60 bpm NSR—these distributions are consistent with a \~7 bpm institutional SB boundary divergence rather than a physiological difference in sinus rhythm.
3. *Forensic audit of the Chapman-Shaoxing LBBB anomaly:* Mapping `LFBBB` (LAFB) and `LBBBB` (LPFB) onto `164909002` in `ecg-arrhythmia 1.0.0` produced 34/205 (16.59%) physiologically impossible LBBB+RBBB co-labels exclusively in Chapman-Shaoxing (vs. 0.0% in PTB-XL, Ningbo, and G12EC). This mapping collapse *partially explains* the zero-shot Chapman LBBB AUROC drop (0.8101 for ECG-JEPA FT vs. 0.9890 for ECG-JEPA FT [0.9935 for LP] on Ningbo, and 0.9588–0.9827 [mean 0.9715] across G12EC replicates): excluding the 34 LBBB+RBBB co-labeled records raises ECG-JEPA FT Chapman LBBB AUROC from 0.8101 to 0.8394 (ECG-JEPA LP: 0.8096 → 0.8290; XResNet1D101: 0.8694 → 0.8665), indicating residual LAFB/LPFB contamination even among LBBB-only records (PTB-XL spurious LAFB/LPFB AUROC 0.6189–0.6772). On the uncontaminated 5-class Chapman slice (excluding LBBB), ECG-JEPA (0.9840–0.9849) consistently outperforms XResNet1D101 (0.9824), aligning with PTB-XL and Ningbo.

#figure(
  image("../reports/figures/xqrs_hr_audit.png", width: 100%),
  caption: [Objective `wfdb.processing.xqrs` heart-rate audit validated on 4,995 MIMIC-IV-ECG subjects (_ρ_ = 0.9806, median AE 0.52 bpm) and applied across PTB-XL, Chapman-Shaoxing, and Ningbo, showing a \~7 bpm difference in median labeled SB heart rate (48.5 vs. 55.8–55.9 bpm) alongside 16.30% vs. 0.84%–1.24% sub-60 bpm NSR while STach remains aligned (> 100 bpm).],
) <fig-xqrs>

== 4.2 Source Baselines and Development Adaptation (PTB-XL, Chapman-Shaoxing, Ningbo)

On PTB-XL internal fold 10 (_n_ = 2,198), ECG-JEPA (FT) (0.9861 Macro-AUROC) and frozen ECG-JEPA (SSL+LP) (0.9860, ECE = 0.0074, |CITL| = 0.2004, slope 0.9639) outperform clean-room XResNet1D101 (0.9829, +0.0033, _p_ ≤ 0.004). Under zero-shot transfer to Chinese cohorts, ranking remains high (0.955–0.987 Macro-AUROC; SB AUROC 0.973–0.992), yet SB suffers severe calibration collapse (CITL = +5.26 to +7.83, ECE = 0.32–0.36). Across 176 budget-accounted runs on Chapman-Shaoxing (_K_ = 5/5/3) and Ningbo (_K_ = 3/3/1):

- *L1 Saerens EM succeeds under pure prior shift (STach) yet fails under policy/taxonomy shift:* On STach, EM recovers target prevalence (14.90% vs. true 15.28% on Chapman), slashing STach CITL (+1.713 → +0.223, ECE 0.0310 → 0.0045) with zero labels. Globally, however, SB concept shift and AF/AFL overlap cause EM to worsen |CITL| on Chapman-Shaoxing (+0.231, _p_#sub[holm] = 0.016) and Ningbo (1.774 → 2.039).
- *L2 BCTS (_N_ = 256, 7 params)* reduces |CITL| *4.8×* (ECG-JEPA: 2.501 → 0.523, _p_#sub[holm] = 0.016) to *7.8×* (XResNet1D101: 3.226 → 0.413) on Chapman-Shaoxing and *4.4×* (1.774 → 0.399) to *6.2×* (2.853 → 0.460) on Ningbo, lifting Chapman 50–60 bpm SB sensitivity *49×* (1.90% → 92.63%, reducing zone misses from 1,650 to 124 out of 1,682 true cases).
- *L3 Linear vs. L4 Arm S, Arm B, and L5 Full FT:* On Chapman-Shaoxing, frozen-feature L3 Linear significantly outperformed L4 Arm S at _N_ = 1,024 (0.9752 vs. 0.9717, _δ_ = −0.0035 [−0.0054, −0.0016], _p_#sub[holm] = 0.016) and led point-wise at _N_ = 256 (0.9580 vs. 0.9559, untested), whereas L4 Arm S surpassed L3 only at _N_ = pool (0.9920 vs. 0.9822, untested in the Phase 3 Holm family). Arm S beat Arm B by +0.0583 (Chapman) to +0.0908 (Ningbo) AUROC at _N_ = 256. On masked Ningbo `af_or_afl` (zero target AF labels), Arm S preserves source AF discrimination across _N_ = 256 (0.9586–0.9750 across _K_ = 3 draws) and reaches 0.9892 (CITL +2.60 → +0.89) on the single _K_ = 1 `pool` draw, whereas Arm B produces erratic AF scores spanning 0.21–0.91 (0.2138 at `pool`, 0.4946–0.6602 at _N_ = 256, 0.4344–0.9125 at _N_ = 1,024). At `pool`, Arm S exceeds L5 Full FT on Chapman (0.9920 vs. 0.9908, _p_#sub[holm] = 0.034) and on the single Ningbo _K_ = 1 draw (0.9929 vs. 0.9916) with 2.6× to 3.2× lower |CITL| and max `fp32` merge drift ≤ 7.63×10#super[−6].

== 4.3 Single-Pass Locked External Evaluation on G12EC

On cryptographically locked G12EC (_n_ = 10,277 QA-valid, 114 replicates, zero holdout-label leakage, max LoRA `fp32` merge diff 3.81×10#super[−6]), *all four primary hypotheses (H1–H4, 6-test Holm-Bonferroni family) were confirmed* (@tbl-hypotheses, @fig-g12ec-ladder, Supplementary Figure S2), matching the original 8-test _B_ = 1,000 single-pass output. Full G12EC ladder metrics are summarized in @tbl-g12ec-ladder.

*Per-class zero-shot calibration decomposition on G12EC:* Decomposing JEPA L0 miscalibration (macro |CITL| = 1.8660, macro ECE = 0.0392, 5-replicate means) shows that *SB* is the single largest contributor (CITL = +3.970, *35.5%* of macro |CITL| and *53.1%* of total ECE, SB ECE = 0.1248, SB AUROC mean 0.9783 [range 0.9764–0.9794, rep 0 0.9794]), but multi-class shifts on *LBBB* (|CITL| = 2.900, 25.9%, ECE = 0.0102), *STach* (|CITL| = 2.394, 21.4%, ECE = 0.0315, prevalence shift 3.8% → 12.2%), and *1AVB* (|CITL| = 1.026, 9.2%, ECE = 0.0270) also weigh substantially on macro |CITL| (AF 0.497, RBBB 0.409). XResNet L0 (macro |CITL| = 2.2408, macro ECE = 0.0456, SB AUROC mean 0.9723 [range 0.9701–0.9742]) exhibits the same pattern: SB accounts for 41.6% of macro |CITL| (+5.589) and 53.5% of total ECE (0.1462), alongside 1AVB (2.085), STach (1.991), RBBB (1.734), AF (1.191), and LBBB (0.855).

#figure(
  kind: table,
  caption: [Primary hypothesis tests on cryptographically locked G12EC (_n_ = 10,277 QA-valid; _B_ = 1,000 / 2,500 cohort-consistent replicate-averaged paired bootstrap; step-down Holm-Bonferroni FWER).],
  block(breakable: false)[
    #booktable(
      columns: (1.02fr, 2.32fr, 0.95fr, 0.65fr, 0.65fr, 0.78fr, 1.55fr, 0.80fr, 1.12fr),
      align: (left, left, left, right, right, right, left, right, left),
      text_size: 7.0pt,
      header: (
        [Hyp.],
        [Comparison (B − A)],
        [Metric],
        [Val A],
        [Val B],
        [Delta],
        [95% Bootstrap CI],
        [_p_#sub[holm]#super[†]],
        [Verdict],
      ),
      rows: (
        ([`H1_em`], [JEPA L1 EM (0) − L0 (0)], [|CITL|], [1.8660], [1.7636], [−0.1023], [[−0.1438, −0.0642]], [≤0.0040], [Confirmed]),
        ([`H1_adabn`], [XResNet L1 AdaBN+EM − L0], [|CITL|], [2.2408], [1.7896], [−0.4511], [[−0.5320, −0.2865]], [≤0.0040], [Confirmed]),
        ([`H2_bcts`], [JEPA L2 BCTS (256) − L0 (0)], [|CITL|], [1.8660], [0.4391], [*−1.4269*], [[−1.5568, −1.2753]], [≤0.0040], [Confirmed]),
        ([`H3_256`], [JEPA L4 Arm S − Arm B (256)], [AUROC], [0.8966], [0.9686], [*+0.0719*], [[+0.0673, +0.0766]], [≤0.0040], [Confirmed]),
        ([`H3_1024`], [JEPA L4 Arm S − Arm B (1024)], [AUROC], [0.9666], [0.9718], [*+0.0052*], [[+0.0026, +0.0078]], [≤0.0040], [Confirmed]),
        ([`H4_pool_ni`], [JEPA L4 Arm S − L5 FT (pool)], [AUROC (NI)], [0.9725], [0.9773], [*+0.0048*], [[+0.0026, +0.0070]#super[∗]], [≤0.0024], [Non-inferior]),
      ),
    )
    #v(0.25em)
    #text(font: "DejaVu Sans", size: 6.9pt, fill: muted)[
      #super[∗]For `H4_pool_ni` (margin −0.010), the read-only _B_ = 2,500 reanalysis (`g12ec_primary_preregistered_hypotheses.csv`) yields one-sided 95% lower bound +0.0031 > −0.010 (_p_#sub[holm] ≤ 0.0060 at _B_ = 1,000; ≤ 0.0024 at _B_ = 2,500). #super[†]All six _p_#sub[holm] values sit at the exact bootstrap resolution floor (2/(_B_+1)×multiplicity for two-sided tests; 1/(_B_+1)×6 for one-sided `H4_pool_ni`). In the original 8-test _B_ = 1,000 single-pass table (`phase4_g12ec_hypotheses_holm.csv`), all five superiority tests reached the floor _p_#sub[holm] = 0.014 and H4 passed (two-sided `ci_low = +0.0028`, _p_#sub[holm] uncomputed for H4). In the separate exploratory superiority family, L4 Arm S (`pool`) also surpassed L5 Full FT on AUROC (_p_#sub[holm] ≤ 0.0056) and |CITL| (−0.2921, _p_#sub[holm] ≤ 0.0056).
    ]
  ]
) <tbl-hypotheses>

#figure(
  kind: table,
  caption: [Locked external G12EC adaptation ladder (`seed = 42`), fixed-threshold (_p_ ≥ 0.5) F1, label-rich 5-fold OOF Sens\@Spec=95%, and exploratory SB Decision Curve Net Benefit (_p_#sub[t] = 0.05).],
  block(breakable: false)[
    #booktable(
      columns: (1.85fr, 0.78fr, 0.68fr, 0.68fr, 0.60fr, 0.66fr, 0.72fr, 1.38fr, 0.68fr, 1.38fr),
      align: (left, right, right, right, right, right, right, left, right, left),
      text_size: 6.9pt,
      pad_x: 2.8pt,
      pad_y: 2.8pt,
      header: (
        [Method (_N_)],
        [Params],
        [AUROC],
        [AUPRC],
        [Brier],
        [|CITL|],
        [#box[|Slp−1|]],
        [F1\@0.5 \ [95% CI]],
        [Sens95#super[∗]],
        [SB NB (0.05)#super[†] \ [95% CI]],
      ),
      rows: (
        ([JEPA L0 (0)], [0], [0.9674], [0.8016], [0.0405], [1.8660], [0.3831], [0.6456 \ [0.630, 0.660]], [0.8910], [0.0777 \ [0.072, 0.083]]),
        ([JEPA L1 EM (0)], [0], [0.9674], [0.8016], [0.0383], [1.7636], [0.3830], [0.6588 \ [0.643, 0.673]], [0.8910], [0.0928 \ [0.086, 0.099]]),
        ([JEPA L2 BCTS (256)], [7], [0.9674], [0.8016], [0.0268], [0.4391], [0.3681], [0.7397 \ [0.726, 0.752]], [0.8910], [0.1419 \ [0.134, 0.150]]),
        ([JEPA L3 Lin (256)], [4,614], [0.9704], [0.8206], [0.0231], [0.5228], [0.2634], [0.7747 \ [0.763, 0.785]], [0.9081], [0.1538 \ [0.146, 0.162]]),
        ([JEPA L3 Lin (1024)], [4,614], [0.9715], [0.8321], [0.0207], [0.2101], [0.1607], [0.7915 \ [0.780, 0.803]], [0.9139], [0.1560 \ [0.148, 0.164]]),
        ([JEPA L3 Lin (pool)], [4,614], [0.9766], [0.8670], [0.0183], [*0.0741*], [*0.1159*], [0.8218 \ [0.809, 0.833]], [0.9310], [0.1560 \ [0.147, 0.164]]),
        ([JEPA L4 Arm S (256)], [446,982], [0.9686], [0.8206], [0.0226], [0.5337], [0.2654], [0.7767 \ [0.765, 0.788]], [0.9058], [0.1553 \ [0.147, 0.163]]),
        ([JEPA L4 Arm S (1024)], [446,982], [0.9718], [0.8378], [0.0201], [0.2981], [0.2215], [0.7980 \ [0.786, 0.809]], [0.9156], [0.1584 \ [0.150, 0.166]]),
        ([JEPA L4 Arm S (pool)], [446,982], [*0.9773*], [*0.8745*], [*0.0166*], [0.1087], [0.1382], [*0.8281* \ [0.816, 0.840]], [*0.9364*], [*0.1597* \ [0.151, 0.168]]),
        ([JEPA L5 Full FT (pool)], [85.4M], [0.9725], [0.8635], [0.0182], [0.4008], [0.4705], [0.8245 \ [0.812, 0.836]], [0.9241], [0.1587 \ [0.150, 0.167]]),
        ([XResNet L0 (0)], [0], [0.9681], [0.8123], [0.0453], [2.2408], [0.3344], [0.5863 \ [0.572, 0.600]], [0.8802], [0.0439 \ [0.040, 0.048]]),
        ([XResNet L2 BCTS (256)], [7], [0.9681], [0.8123], [0.0268], [0.3017], [0.2828], [0.7432 \ [0.731, 0.755]], [0.8802], [0.1445 \ [0.136, 0.152]]),
        ([XResNet L3 Lin (pool)], [24,582], [0.9750], [0.8564], [0.0193], [0.1193], [0.0722], [0.8048 \ [0.792, 0.817]], [0.9253], [0.1570 \ [0.148, 0.165]]),
        ([XResNet L5 FT (pool)], [33.0M], [0.9726], [0.8560], [0.0197], [0.2581], [0.2869], [0.8037 \ [0.792, 0.816]], [0.9228], [0.1574 \ [0.149, 0.166]]),
      ),
    )
    #v(0.25em)
    #text(font: "DejaVu Sans", size: 6.9pt, fill: muted)[
      #super[∗]Label-rich 5-fold stratified OOF Sens\@Spec=95% diagnostic evaluated outside budget _N_ (achieved Spec 0.9497–0.9500). #super[†]Exploratory SB Treat-All baseline at _p_#sub[t]=0.05 is NB = 0.1189 (_K_=5) / 0.1187 (_K_=3 `pool`); 95% CIs rounded to 3 decimals for table width (4-decimal values in text and CSVs).
    ]
  ]
) <tbl-g12ec-ladder>

- *Exact SB HR-zone replication on G12EC (@fig-g12ec-sb):* In replicate 0 (_n_ = 5,139), *93.57% (626/669)* of all JEPA L0 SB false negatives occurred inside the 50–60 bpm policy-disagreement zone—missing 626/645 (97.05%) of true SB cases in that zone (2.95% sensitivity vs. 88.55% below 50 bpm, where only 19/166 were missed). XResNet L0 showed the identical pattern (0.16% sensitivity in 50–60 bpm, 644/645 missed). On G12EC, 7-parameter L2 BCTS (256) achieved *partial* recovery inside 50–60 bpm (44.81% sensitivity for JEPA, 54.26% for XResNet, compared with 92.63% on Chapman-Shaoxing where SB prevalence is 38.0% vs. 16.2% on G12EC), while head/backbone adaptation recovered most misses (L3 Lin 1024: 84.34%; L4 Arm S 1024: 88.84%, 100.0% < 50 bpm, 99.76% specificity ≥ 60 bpm; L5 FT pool: 93.49%).
- *Pre-specified sensitivity slices:* Restricting G12EC to adults (age ≥ 18, mean _n_ = 5,101 / 5,139) changed Macro-AUROC by at most 0.0001 across all 26 method-budget pairs. Evaluating the rhythm-annotated subset (`has_rhythm_label == 1`, 56.0%, mean _n_ = 2,891) increased Macro-AUROC across all 26 pairs by *+0.0003 to +0.0178* (largest jump on JEPA L4 Arm B at _N_ = 256: 0.8966 → 0.9144; JEPA L4 Arm S `pool`: 0.9773 → 0.9796), while introducing *64/325 pairwise rank inversions* among closely spaced methods (e.g., Arm B `pool` 0.9806 > Arm S `pool` 0.9796; XResNet L3 `pool` 0.9789 > JEPA L3 `pool` 0.9775; XResNet L0 0.9750 > JEPA L4 Arm S at _N_ = 256/1,024, 0.9705/0.9747). Importantly, |CITL| *degraded substantially* on this subset (L0: 1.866 → 2.039; L2 BCTS\@256: 0.439 → 0.808, narrowing BCTS reduction from 4.2× to \~2.5×; L3 `pool`: 0.074 → 0.498; L4 Arm S `pool`: 0.109 → 0.587), consistent with models being calibrated against full-cohort labels (where the 44.0% unannotated G12EC records are treated as negative per PhysioNet Challenge convention) while conditional rhythm prevalence is higher inside the annotated slice (Section 6).

#figure(
  image("../reports/figures/phase4_g12ec_ladder.png", width: 100%),
  caption: [Locked single-pass G12EC adaptation ladder (L0–L5) across target label budgets _N_ ∈ {0, 256, 1024, pool}, contrasting Macro-AUROC, |CITL|, and calibration slope across ECG-JEPA and XResNet1D101.],
) <fig-g12ec-ladder>

#figure(
  image("../reports/figures/phase4_g12ec_sb_hr_zone.png", width: 100%),
  caption: [Physiological heart-rate zone decomposition of G12EC SB predictions (replicate 0, _n_ = 5,139: < 50 bpm, 50–60 bpm policy-disagreement zone, ≥ 60 bpm), showing that 93.57% (626/669) of zero-shot JEPA L0 false negatives concentrate inside 50–60 bpm (2.95% sensitivity), with partial recovery under L2 BCTS (256) (44.81%) and strong recovery under L3 Lin (1024) (84.34%) and L4 Arm S (1024) (88.84%).],
) <fig-g12ec-sb>

== 4.4 Clinical Utility, Pareto Frontier, and Demographic Fairness (Exploratory)

All exploratory clinical and fairness estimates report _B_ = 1,000 cohort-consistent cluster bootstrap 95% CIs computed strictly read-only on immutable saved prediction parquets. Fixed-threshold (_p_ ≥ 0.5) metrics and Decision Curve Analysis strictly respect budget _N_ (zero holdout labels read), whereas 5-fold stratified OOF Sens\@Spec=95% and Spec\@Sens=90% learn fold cutoffs on \~80% of the evaluation holdout (\~4,111 labels on G12EC) and are flagged strictly as label-rich ROC diagnostics outside _N_ (agreeing with in-sample ROC operating points within ≤ 0.0021 on G12EC and ≤ 0.0027 on Chapman-Shaoxing).

- *Actionable Pareto frontier (L2 → L3 → L4):* On G12EC, frozen-feature L3 Linear (4,614 params) showed no statistically significant difference in Macro-AUROC from L4 Arm S after Holm-Bonferroni correction across _N_ = 256 (0.9704 vs. 0.9686, nominal L3 > L4, _δ_ = −0.0018, _p_#sub[raw] = 0.033, _p_#sub[holm] = 0.098), _N_ = 1,024 (0.9715 vs. 0.9718, _p_#sub[holm] = 0.867), and _N_ = pool (0.9766 vs. 0.9773, _p_#sub[holm] = 0.867)—noting that formal equivalence was not tested—achieved the lowest `pool` |CITL| (0.0741 vs. 0.1087), and outperformed fixed-schedule L5 (+0.0042 AUROC, _p_#sub[holm] = 0.0096). Conversely, L4 Arm S achieved the highest point estimates at `pool` in Macro-AUPRC (0.8745), Brier (0.0166), fixed-threshold F1 (0.8281 [0.8156, 0.8395] vs. L3 0.8218 [0.8091, 0.8331]), exact-match rate (88.39% [87.72%, 89.05%] vs. L0 74.52% [73.61%, 75.45%]), and—as an auxiliary label-rich ROC diagnostic outside _N_—5-fold OOF Sens\@Spec=95% (0.9364 [0.9274, 0.9450], achieved Spec 0.9497, vs. L0 0.8910 [0.8799, 0.9012] and L5 0.9241 [0.9148, 0.9332]), alongside comparable multi-label alert-rate alignment (L4 0.4778 and L5 0.4810 alerts/ECG vs. true 0.4897 labels/ECG, compared with L0 0.2966).
- *Decision Curve Analysis shows negative net utility of uncalibrated zero-shot transfer (@fig-dca):* In ECG screening workflows, low threshold probabilities (_p_#sub[t] = 0.05–0.10, reflecting a 19:1 to 9:1 tolerance of false positives per true positive) correspond to low-cost confirmatory actions such as automated over-reading or clinician review rather than invasive intervention for typically benign SB. At these thresholds on G12EC SB, zero-shot JEPA L0 yields *strictly lower Net Benefit than Treat-All* (_p_#sub[t] = 0.05: NB = 0.0777 [0.0716, 0.0833] vs. Treat All = 0.1189, gain −0.0411 [−0.0475, −0.0350]; _p_#sub[t] = 0.10: NB = 0.0564 vs. 0.0699, gain −0.0135 [−0.0206, −0.0061]). Seven-parameter L2 BCTS (_N_ = 256) immediately restores Net Benefit above Treat-All (_p_#sub[t] = 0.05: NB = 0.1419 [0.1335, 0.1503], gain +0.0231 [+0.0223, +0.0237]). Among adapted models at _p_#sub[t] = 0.05, L4 Arm S (`pool`) attains the highest point estimate (NB = 0.1597 [0.1511, 0.1679], gain +0.0409 [+0.0401, +0.0417], declining monotonically to 0.1450 [0.1361, 0.1532] at _p_#sub[t] = 0.50), with overlapping 95% CIs relative to L5 Full FT (0.1587 [0.1502, 0.1667]) and L3 Linear (0.1560 [0.1469, 0.1643]).
- *Demographic subgroup fairness (`sex` and `age_band`; @fig-fairness):* L4 Arm S (`pool`) improves point-estimate discrimination and calibration across every known sex and age stratum (Female AUROC 0.9825 [0.9783, 0.9866], |CITL| = 0.173; Male AUROC 0.9733 [0.9678, 0.9782], |CITL| = 0.168; < 50 AUROC 0.9715 [0.9518, 0.9862], |CITL| = 0.357; 50–69 AUROC 0.9722 [0.9662, 0.9785], |CITL| = 0.183; ≥70 AUROC 0.9776 [0.9719, 0.9823], |CITL| = 0.196; the small `age_band = Unknown` stratum, mean _n_ = 38.2–43.5, is excluded from fairness claims due to small-sample instability). Formal hypothesis tests of subgroup gap differences were not performed; descriptively, two patterns warrant attention: (i) a persistent *sex discrimination gap* (Female 0.9825 [0.9783, 0.9866] vs. Male 0.9733 [0.9678, 0.9782], point-estimate gap 0.0092 under L4 Arm S `pool`, narrowed from 0.0150 under L0 [0.9761 vs. 0.9611], while sex calibration is balanced at |CITL| = 0.173 vs. 0.168); and (ii) a < 50 vs. ≥70 point-estimate AUROC gap narrowing from 0.0204 (L0) to 0.0061 (L4 Arm S), where the < 50 95% CI is wide ([0.9518, 0.9862]) and higher residual < 50 |CITL| (0.357) is consistent with lower arrhythmia prevalence and smaller positive counts in younger adults rather than an established causal mechanism.

#figure(
  image("../reports/figures/g12ec_decision_curves.png", width: 100%),
  caption: [Exploratory Vickers & Elkin Decision Curve Analysis on locked G12EC (_B_ = 1,000 cluster bootstrap 95% CIs), showing that uncalibrated zero-shot L0 falls strictly below Treat-All on SB at low confirmatory-review thresholds (_p_#sub[t] = 0.05–0.10), whereas 7-parameter L2 BCTS restores positive Net Benefit and L3/L4/L5 achieve comparable high utility (overlapping CIs, highest point estimate under L4 Arm S).],
) <fig-dca>

#figure(
  image("../reports/figures/g12ec_subgroup_fairness.png", width: 92%),
  caption: [Exploratory sex and age-band (< 50, 50–69, ≥70) fairness audit on locked G12EC, reporting Macro-AUROC with _B_ = 1,000 cluster bootstrap 95% CIs alongside |CITL| point estimates across adaptation rungs.],
) <fig-fairness>

== 4.5 Post-Lock Development Extensions: Fair L5 Ablation and 3-Seed × 3-Architecture Replication

Without re-opening locked G12EC, we conducted two supplementary development-cohort studies summarized in @tbl-phase5, @fig-fairl5, and @fig-multiseed:

1. *Budget-matched Fair L5 (85/15 internal early stopping + 3-config LR/WD grid + post-hoc BCTS) vs. L4 Arm S and L3 (@fig-fairl5):* Reserving 15% of _N_ = pool strictly inside `LabelBudgetLedger` (`n_labels_spent == pool_n`, giving L5 a larger 3-config × 12–20 epoch search vs. 1-config × 10 epochs for L4, and reusing the same 15% split for post-hoc BCTS) shows that early stopping + LR/WD selection _alone_ (`L5_fair_es` raw) worsens |CITL| relative to `L5_fixed_8ep` on both Chapman-Shaoxing (0.6821 → 0.8140) and Ningbo (0.9636 → 1.0582). Pairing with 7-parameter *post-hoc BCTS* (`L5_fair_es_bcts`; _T_ = 1.53–1.80 on Chapman, 1.30 on Ningbo) drives the entire calibration rescue: relative to `L5_fixed_8ep`, `L5_fair_es_bcts` cuts |CITL| by −0.3616 (0.6821 → 0.3205, _p_#sub[holm] = 0.012) and |Slope − 1| 3.0× (0.4149 → 0.1366) on Chapman-Shaoxing (_K_ = 3), and by −0.6425 (0.9636 → 0.3212, _p_#sub[holm] = 0.012; |Slope − 1| 6.8×, 0.4879 → 0.0714) on the single Ningbo _K_ = 1 draw (where _p_#sub[holm] reflects evaluation-holdout bootstrap variance only, not draw-to-draw variance). Even against this generously tuned L5+BCTS ceiling, 191×-smaller L4 Arm S (446,982 params, `fp32` merge diff ≤ 7.63×10#super[−6]) shows no significant AUROC deficit on Chapman (`L4_fixed` 0.9918 vs. 0.9905, _p_#sub[raw] = 0.026, _p_#sub[holm] = 0.104; `L4_es_bcts` 0.9914, _p_#sub[holm] = 0.486) or Ningbo (_K_ = 1: `L4_es_bcts` 0.9941 vs. 0.9921, _p_#sub[holm] = 0.749), while attaining the lowest slope error on Chapman (0.0782 vs. 0.1366). On Chapman-Shaoxing at _N_ = pool (where LAFB/LPFB → LBBB taxonomy contamination requires full-pool adaptation), L3 Linear (0.9863) trails `L5_fair_es_bcts` (0.9905) by −0.0043 AUROC (_p_#sub[holm] = 0.012), while L4 Arm S reaches 0.9914–0.9918 (a direct L3 vs. L4 test was not run at _N_ = pool, whereas at lower budget _N_ = 1,024 on Chapman, L3 significantly outperformed L4, Section 4.2). On the single Ningbo _K_ = 1 draw (_N_ = 16,664), 100% SSL-unseen XResNet1D101 with Fair ES+BCTS reaches 0.9942 AUROC and |CITL| = 0.1964 (point estimate comparable to ECG-JEPA L4 0.9941).
2. *Multi-seed PTB-XL source training (_S_ = 3 seeds: 42, 137, 2026) across 3 architectures (@tbl-phase5, @fig-multiseed):* Across 9 source checkpoints, internal PTB-XL fold-10 variance is minimal: ECG-JEPA FT (0.9858 ± 0.0002), XResNet1D101 (0.9833 ± 0.0005), and compact 0.92M-param 100% SSL-unseen InceptionTime1D (0.9811 ± 0.0013, 93× smaller than ECG-JEPA). Zero-shot L0 calibration collapse (|CITL| = 1.67–2.39), L1 failure on Chapman, and universal 7-parameter L2 BCTS (_N_ = 256) mean |CITL| rescue (*3.3× to 11.7×* reduction) replicate across every architecture and all three seeds (descriptive cross-seed |CITL| SD ratios 1.10×–15.1×; with _df_ = 2, variance ratios are not statistically distinguishable from 1.0). Quantifying SSL exposure asymmetry on Ningbo, ECG-JEPA L0 starts +0.0108 AUROC above SSL-unseen XResNet1D101 (0.9867 vs. 0.9759), yet _N_ = pool adaptation narrows the gap to 0.0014 (0.9935 vs. 0.9921 L3), while compact InceptionTime1D L3 achieves the lowest adapted |CITL| on both Chapman (0.1685) and Ningbo (0.1354).

#figure(
  kind: table,
  caption: [Post-lock development extensions: (A) budget-matched Fair L5 ablation on Chapman-Shaoxing (_K_ = 3, _N_ = pool) and (B) 3-seed (42, 137, 2026) × 3-architecture replication on Chapman-Shaoxing and Ningbo (mean ± SD across replicates/seeds).],
  block(breakable: false)[
    #booktable(
      columns: (2.06fr, 1.3fr, 0.8fr, 1.62fr, 0.7fr, 1.25fr, 1.95fr, 1.22fr),
      align: (left, left, right, left, right, left, left, left),
      text_size: 6.7pt,
      pad_x: 3.4pt,
      pad_y: 3.0pt,
      header: (
        [Experiment / Model],
        [Cohort (_N_)],
        [Params],
        [Macro-AUROC],
        [AUPRC],
        [Brier#super[∗]],
        [|CITL|#super[∗]],
        [|Slope − 1|#super[∗]],
      ),
      rows: (
        ([*A. Fair L5 Ablation (_K_=3)*], [], [], [], [], [], [], []),
        ([ECG-JEPA L3 Linear], [Chapman (pool)], [4,614], [0.9863 ± 0.0022], [0.8688], [0.0114], [0.1472], [0.1674]),
        ([ECG-JEPA L4 Arm S (fixed)], [Chapman (pool)], [446,982], [*0.9918* ± 0.0014], [0.8869], [*0.0096*], [0.2314], [0.1702]),
        ([ECG-JEPA L4 Arm S (ES+BCTS)], [Chapman (pool)], [446,982], [0.9914 ± 0.0018], [0.8833], [0.0098], [0.2890], [*0.0782*]),
        ([ECG-JEPA L5 (fixed 8 ep)], [Chapman (pool)], [85.4M], [0.9909 ± 0.0020], [*0.8916*], [0.0099], [0.6821], [0.4149]),
        ([ECG-JEPA L5 (Fair ES raw)], [Chapman (pool)], [85.4M], [0.9905 ± 0.0025], [0.8875], [0.0101], [0.8140], [0.4316]),
        ([ECG-JEPA L5 (Fair ES+BCTS)], [Chapman (pool)], [85.4M], [0.9905 ± 0.0025], [0.8875], [0.0098], [0.3205], [0.1366]),
        ([XResNet L5 (Fair ES+BCTS)], [Chapman (pool)], [33.0M], [0.9884 ± 0.0019], [0.8817], [0.0118], [0.3313], [0.1816]),
        ([*B. 3-Seed × 3-Arch (_S_=3)*], [], [], [], [], [], [], []),
        ([ECG-JEPA FT (L0 → L2 BCTS)], [Chapman (0→256)], [0 → 7], [0.9613 ± 0.0037], [0.8033], [0.066 → 0.022], [1.827 → 0.560 (*3.3×*)], [0.443 → 0.383]),
        ([XResNet1D101 (L0 → L2)], [Chapman (0→256)], [0 → 7], [0.9615 ± 0.0042], [0.7858], [0.069 → 0.024], [2.387 → 0.453 (*5.3×*)], [0.244 → 0.275]),
        ([InceptionTime1D (L0 → L2)], [Chapman (0→256)], [0 → 7], [0.9591 ± 0.0068], [0.7667], [0.064 → 0.026], [2.199 → 0.421 (*5.2×*)], [0.328 → 0.319]),
        ([ECG-JEPA FT (L0 → L2)], [Ningbo (0→256)], [0 → 7], [0.9867 ± 0.0036], [0.8479], [0.071 → 0.018], [1.670 → 0.396 (*4.2×*)], [0.374 → 0.307]),
        ([XResNet1D101 (L0 → L2)], [Ningbo (0→256)], [0 → 7], [0.9759 ± 0.0028], [0.8160], [0.074 → 0.021], [2.233 → 0.191 (*11.7×*)], [0.187 → 0.197]),
        ([InceptionTime1D (L0 → L2)], [Ningbo (0→256)], [0 → 7], [0.9751 ± 0.0006], [0.8133], [0.066 → 0.023], [1.750 → 0.240 (*7.3×*)], [0.218 → 0.183]),
      ),
    )
    #v(0.25em)
    #text(font: "DejaVu Sans", size: 6.9pt, fill: muted)[
      #super[∗]In Section B, Brier, |CITL|, and |Slope − 1| transition pairs are rounded to 3 decimals for table width; full 4-decimal values are reported in `reports/manuscript.md` and `reports/tables/phase5b_multiseed_summary.csv`.
    ]
  ]
) <tbl-phase5>

#figure(
  image("../reports/figures/phase5a_fair_l5_ablation.png", width: 100%),
  caption: [Budget-matched Fair L5 ablation on Chapman-Shaoxing (_K_ = 3), isolating internal 85/15 early stopping + LR/WD grid from post-hoc BCTS and comparing against 191×-smaller L4 Arm S and frozen-feature L3 Linear.],
) <fig-fairl5>

#figure(
  image("../reports/figures/phase5b_multiseed_3arch.png", width: 100%),
  caption: [Three-seed (42, 137, 2026) replication across three model families (ECG-JEPA FT, XResNet1D101, and 0.92M-parameter InceptionTime1D), confirming architecture-invariant zero-shot calibration collapse and universal 7-parameter BCTS rescue (3.3×–11.7× |CITL| reduction).],
) <fig-multiseed>

// =========================================================================
// SECTION 5. DISCUSSION
// =========================================================================

= 5. Discussion

Our empirical findings challenge two entrenched assumptions in clinical ECG machine learning: (1) that strong external AUROC implies safe cross-hospital transfer, and (2) that full end-to-end fine-tuning represents the practical adaptation ceiling. Even on G12EC (unseen in upstream SSL weights), zero-shot discrimination remains high (0.967–0.968 Macro-AUROC; 5-replicate mean 0.978 for JEPA and 0.972 for XResNet on SB) while probability calibration collapses so severely (SB contributing 53.1% of JEPA L0 ECE alongside multi-class prior shifts on STach, LBBB, and 1AVB) that exploratory Decision Curve Net Benefit drops *below Treat-All* at low confirmatory-review thresholds (_p_#sub[t] = 0.05–0.10). Objective QRS auditing indicates that the SB calibration gap co-occurs with preserved waveform ranking and is consistent with an institutional annotation-boundary divergence grounded in cardiology guidelines: the PTB-XL annotation workflow predominantly reserves `SBRAD` for deeper bradycardia (< 50 bpm, mirroring the 2018 ACC/AHA/HRS threshold [26] and leaving 16.30% of NSR below 60 bpm), whereas Chapman-Shaoxing and Ningbo enforce < 60 bpm (0.84%–1.24% sub-60 NSR) and 96.8% (811/838) of replicate-0 G12EC SB cases fall below 60 bpm (77.0% inside 50–60 bpm).

Similarly, forensic auditing demonstrates why uncritical pooling of public SNOMED-CT labels corrupts cross-hospital benchmarking. In Chapman-Shaoxing, the upstream collapse of LAFB/LPFB into LBBB created impossible LBBB+RBBB co-labels (16.6%) that partially degraded ECG-JEPA LBBB AUROC (0.8101 full vs. 0.8394 excluding LBBB+RBBB, whereas XResNet1D101 showed 0.8694 vs. 0.8665); in Ningbo, AF collapsed completely into AFL (22.6%) while pediatric limb-only ECGs with zeroed precordial channels triggered adult STach rules; and in MIMIC-IV-ECG, 100% of audited files use non-canonical lead ordering (`aVF` stored before `aVL`). Programmatic channel-name selection, physical-unit enforcement, and physiological auditing (`xqrs` heart rate, spectral PSD, impossibility checks) should therefore be mandatory precursors to clinical ECG modeling.

From a deployment engineering perspective, our strictly label-accounted ladder yields a concrete, tiered workflow grounded strictly in in-budget metrics along the empirical Pareto frontier:

1. *Tier 1 — Mandatory Recalibration (L2 BCTS, _N_ = 256, 7 parameters):* Never deploy uncalibrated L0 or rely solely on label-free L1 (Saerens EM / AdaBN), which fails whenever concept or taxonomy shift violates pure prior-shift assumptions. Fitting 7 scalar BCTS parameters on 256 audited target ECGs immediately restores positive DCA Net Benefit above Treat-All and cuts |CITL| 3.3×–11.7× across every tested architecture.
2. *Tier 2 — Frozen-Feature Linear Probe (L3 Linear, _N_ = 256–1,024, 4,614 parameters):* In few-to-moderate label regimes (_N_ = 256–1,024), re-training a linear head on frozen embeddings showed no statistically significant AUROC deficit relative to L4 LoRA on G12EC (and significantly outperformed L4 at _N_ = 1,024 on Chapman-Shaoxing, _p_#sub[holm] = 0.016), achieved the lowest G12EC `pool` |CITL| (0.0741), and outperformed fixed-schedule full fine-tuning (+0.0042 AUROC, _p_#sub[holm] = 0.0096) at negligible compute cost.
3. *Tier 3 — Source-Initialized LoRA (L4 Arm S [+ BCTS], _N_ = pool, 446,982 parameters = 0.52%):* When full target-pool labels (_N_ = pool) are available and hospitals exhibit severe taxonomy/representation shifts (such as Chapman LBBB, where L4 leads L3 point-wise only at `pool`) or prioritize top in-budget AUPRC, Brier, fixed-threshold F1\@0.5, and exact-match rate, source-initialized LoRA dominates backbone-direct Arm B, preserves masked source classes (Ningbo `af_or_afl`), merges losslessly in `fp32` (≤ 7.63×10#super[−6]), was confirmed non-inferior to fixed-schedule L5 on G12EC, and showed no statistically significant AUROC deficit relative to generously regularized L5+BCTS on Chapman/Ningbo (_p_#sub[holm] ≥ 0.104; formal NI not tested against L5+BCTS) using 191× fewer trainable weights.

// =========================================================================
// SECTION 6. LIMITATIONS
// =========================================================================

= 6. Limitations

We explicitly document eight methodological limitations to support rigorous appraisal:

1. *SSL Pretraining Exposure and Upstream Benchmark History:* Upstream ECG-JEPA (`multiblock_epoch100.pth`) was pretrained self-supervised on `ecg-arrhythmia 1.0.0` (Chapman-Shaoxing + Ningbo) and CODE-15% [12]. While G12EC (and non-training MIMIC-IV-ECG) were excluded from SSL pretraining weights, Kim [12] evaluated G12EC as a labeled downstream benchmark/ablation in the original ECG-JEPA paper, so indirect upstream architectural selection cannot be fully excluded. Confirming primary calibration and transfer mechanisms on 100% independently designed, SSL-unseen XResNet1D101 and InceptionTime1D mitigates this risk.
2. *Observational Shift Characterization Without Interventional Spectral Ablation:* Our study characterizes label-policy and acquisition shifts observationally via `xqrs` heart-rate distributions, Welch PSD, and frozen site probing; we did not perform interventional signal-harmonization or notch-filtering ablations to isolate causal acquisition effects, nor per-record logistic cutoff regressions across all sites (only aggregate `xqrs` summaries were retained locally after Colab runs). Likewise, the 4-hospital linear site probe (62.9%–68.3%) is partially confounded by institutional diagnostic case-mix (NSR 76.8% in PTB-XL vs. 17.8%–18.2% in Chapman/Ningbo).
3. *Unannotated Rhythm Records in G12EC (44.0% Missing Explicit Rhythm Codes):* Following PhysioNet Challenge 2021 convention, the 44.0% of G12EC records lacking an explicit rhythm SNOMED code are treated as negative for primary evaluation and full-cohort adaptation. As shown in Section 4.3, restricting evaluation to `has_rhythm_label == 1` (56.0%) increases conditional rhythm prevalence, introduces 64/325 pairwise rank inversions among close methods, and degrades |CITL| substantially (L2 BCTS: 0.439 → 0.808; L4 Arm S `pool`: 0.109 → 0.587), directly affecting absolute prevalence, calibration, and DCA estimates.
4. *Post-Freeze Analytical Refinements and L5 Ledger Hardening:* As disclosed in Section 3.4 and Supplementary Section S3, read-only reanalysis separated two exploratory rows from the initial 8-row _B_ = 1,000 hypothesis table into an independent exploratory family, incorporated an exact margin-shifted NI _p_-value into the 6-test primary Holm family with a _B_ = 2,500 check (all primary verdicts unchanged), and commit `17d02bf` hardened L5's `LabelBudgetLedger(budget_n=None)` call after the single-pass G12EC run (`6f28d7b`) without re-running G12EC.
5. *Absence of Upstream Patient Identifiers in Chapman, Ningbo, and G12EC:* Unlike PTB-XL (`patient_id`) and MIMIC-IV-ECG (`subject_id`), PhysioNet headers for `ecg-arrhythmia 1.0.0` and G12EC omit de-identified patient IDs; `patient_id` therefore defaults to `record_id`, making splits and cluster bootstraps record-level on those three cohorts. Unrecorded repeat ECGs from the same patient could slightly narrow bootstrap confidence intervals.
6. *Conditional Bootstrap Variance, Single-Draw Ningbo `pool`, and Phase 5B Archival Scope:* Cohort-consistent paired bootstrap resamples evaluation clusters holding source weights and adaptation draws fixed (Ningbo `pool` uses _K_ = 1, capturing evaluation variance only); source-initialization variance is quantified independently across 3 seeds × 3 architectures in Section 4.5 (PTB-XL test AUROC SD 0.0002–0.0013). Four supplementary Phase 5B multi-seed checkpoints (XResNet1D101 and ECG-JEPA FT seeds 137 and 2026) and Phase 5B per-record predictions were not archived from ephemeral Colab NVMe (all per-run rows, summary tables, and historical SHA-256 digests are preserved in Supplementary Table S1B and `reports/tables/phase5b_multiseed_*`), whereas all three canonical Phase 2 `seed = 42` checkpoints powering Phases 2–4 and locked G12EC plus all three InceptionTime1D seeds (6 files total) are archived with verified SHA-256 digests on Hugging Face (`evertonresende/ecg-shift`, revision `b15d47dffde9e799cd3120a35edd9452510780d9`).
7. *Fixed-Schedule L5 Without Internal Validation in Locked G12EC (Phase 4) and Repo-Local Lock:* Strict zero-leakage budget accounting ran fixed schedules for L3, L4, and L5 on G12EC, contributing to L5 slope overconfidence (0.47–0.62); Section 4.5 directly isolates budget-matched 85/15 internal ES + LR/WD grid + post-hoc BCTS on Chapman-Shaoxing and Ningbo without touching G12EC. Additionally, while `configs/frozen_g12ec_lock.json` and `phase4_g12ec_audit_receipt_v2.json` establish tamper-evident SHA-256 verification within git history prior to Zenodo archival (`v1.0.0`, DOI `10.5281/zenodo.25852878`), the Gate 2 lock was committed repo-locally rather than deposited on an external timestamped registry prior to execution.
8. *Single Source Institution and Adult Predominance:* All supervised source models were trained on PTB-XL (99.39% adult; 133/21,799 [0.61%] pediatric age < 18 per `reports/phase1_report.md`), and excluding 1,576 flat-precordial pediatric Ningbo records preserves 8-lead integrity while restricting generalization claims to adult 12-lead ECG acquisitions.

// =========================================================================
// SECTION 7. CONCLUSIONS
// =========================================================================

= 7. Conclusions

Across 82,293 12-lead ECGs from five hospitals on three continents, cross-hospital degradation manifests primarily as severe probability miscalibration alongside preserved waveform discrimination—illustrated by a \~7 bpm difference in median labeled Sinus Bradycardia heart rate (with SB contributing 53.1% of G12EC zero-shot ECE) compounded by multi-class prevalence shifts and upstream SNOMED-CT/header inconsistencies. Because uncalibrated zero-shot models can deliver strictly lower Decision Curve Net Benefit than universal confirmatory review (Treat-All) despite > 0.96 AUROC, external clinical ECG validation must pair forensic data and physiological auditing with strict label-budget accounting, prioritizing lightweight recalibration (L2 BCTS) and parameter-efficient source-initialized adaptation (L3 / L4 Arm S) over unregularized full-model fine-tuning.

// =========================================================================
// MANDATORY DECLARATIONS (medRxiv & Elsevier AIIM)
// =========================================================================

= Declarations

== Ethics Approval and Informed Consent
This study is a secondary retrospective analysis of five publicly available, fully de-identified PhysioNet 12-lead ECG datasets (PTB-XL 1.0.3, `ecg-arrhythmia 1.0.0`, `challenge-2021 1.0.3`, and MIMIC-IV-ECG 1.0). No new human participants were recruited, no identifiable patient information or individual ages > 89 years are disclosed, no patients or members of the public were involved in study design or conduct, and no prospective clinical intervention was performed; therefore, additional institutional review board (IRB) approval and informed consent were not required.

== CRediT Author Statement
*Éverton Resende:* Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Writing – original draft, Writing – review & editing, Visualization.

== Funding
This research received no external funding from public, commercial, or not-for-profit agencies.

== Competing Interests
The author declares no competing financial or non-financial interests within the past 36 months. This work was conducted independently.

== Data and Code Availability
All clinical ECG waveforms are publicly available from PhysioNet under their original versioned DOIs (PTB-XL 1.0.3: #link("https://doi.org/10.13026/kfzx-aw45")[10.13026/kfzx-aw45] [28]; `ecg-arrhythmia 1.0.0`: #link("https://doi.org/10.13026/wgex-er52")[10.13026/wgex-er52] [29]; `challenge-2021 1.0.3`: #link("https://doi.org/10.13026/34va-7q14")[10.13026/34va-7q14] [30]; MIMIC-IV-ECG 1.0: #link("https://doi.org/10.13026/4nqg-sb35")[10.13026/4nqg-sb35] [10]); no raw waveforms are redistributed. Complete MIT-licensed source code, tests, frozen protocol, and audit tables are openly available at #link("https://github.com/evertonresende/ecg-shift")[https://github.com/evertonresende/ecg-shift] and archived at Zenodo (`v1.0.0`: #link("https://doi.org/10.5281/zenodo.25852878")[10.5281/zenodo.25852878]\; Concept DOI: #link("https://doi.org/10.5281/zenodo.25852877")[10.5281/zenodo.25852877]) [32]. Six verified CC BY 4.0 `.safetensors` source checkpoints (100% isolated from ODbL MIMIC-IV-ECG; downstream ECG-JEPA weights preserve upstream MIT attribution to `sehunfromdaegu/ECG_JEPA`, Copyright (c) 2024 Sehun Kim) are openly hosted on Hugging Face at #link("https://huggingface.co/evertonresende/ecg-shift")[https://huggingface.co/evertonresende/ecg-shift] (pinned revision `b15d47dffde9e799cd3120a35edd9452510780d9`) under an automated one-click non-clinical research acknowledgment gate (requiring a Hugging Face token for programmatic downloads). Complete 27-item TRIPOD+AI checklist mapping and cryptographic provenance tables are provided in the accompanying Supplementary Material.

== Declaration of Generative AI and AI-Assisted Technologies in the Writing Process
During the preparation of this work, the author used large language model coding and writing assistants (Google Gemini and Anthropic Claude) for coding and data-analysis scripting, unit test scaffolding, drafting and editing manuscript prose, and document formatting, under continuous author direction, execution, verification, and full responsibility. After using these tools, the author independently reviewed, executed, audited, and verified all code, statistical tables, bibliographic citations, and manuscript text, and takes full responsibility for the content of the publication.

// =========================================================================
// REFERENCES [1]–[32] (100% API-verified)
// =========================================================================

#pagebreak(weak: true)

= References

#set text(size: 8.5pt)
#set par(leading: 0.49em, spacing: 0.30em, hanging-indent: 1.8em)

+ Goldberger AL, Amaral LAN, Glass L, Hausdorff JM, Ivanov PC, Mark RG, et al. PhysioBank, PhysioToolkit, and PhysioNet: components of a new research resource for complex physiologic signals. _Circulation_. 2000;101(23):e215–e220. #link("https://doi.org/10.1161/01.cir.101.23.e215")[https://doi.org/10.1161/01.cir.101.23.e215]
+ Hannun AY, Rajpurkar P, Haghpanahi M, Tison GH, Bourn C, Turakhia MP, et al. Cardiologist-level arrhythmia detection and classification in ambulatory electrocardiograms using a deep neural network. _Nature Medicine_. 2019;25(1):65–69. #link("https://doi.org/10.1038/s41591-018-0268-3")[https://doi.org/10.1038/s41591-018-0268-3]
+ Ribeiro AH, Ribeiro MH, Paixão GMM, Oliveira DM, Gomes PR, Canazart JA, et al. Automatic diagnosis of the 12-lead ECG using a deep neural network. _Nature Communications_. 2020;11(1):1760. #link("https://doi.org/10.1038/s41467-020-15432-4")[https://doi.org/10.1038/s41467-020-15432-4]
+ Wagner P, Strodthoff N, Bousseljot RD, Kreiseler D, Lunze FI, Samek W, et al. PTB-XL, a large publicly available electrocardiography dataset. _Scientific Data_. 2020;7(1):154. #link("https://doi.org/10.1038/s41597-020-0495-6")[https://doi.org/10.1038/s41597-020-0495-6]
+ Strodthoff N, Wagner P, Schaeffter T, Samek W. Deep learning for ECG analysis: benchmarks and insights from PTB-XL. _IEEE Journal of Biomedical and Health Informatics_. 2021;25(5):1519–1528. #link("https://doi.org/10.1109/JBHI.2020.3022989")[https://doi.org/10.1109/JBHI.2020.3022989]
+ Zheng J, Zhang J, Danioko S, Yao H, Guo H, Rakovski C. A 12-lead electrocardiogram database for arrhythmia research covering more than 10,000 patients. _Scientific Data_. 2020;7(1):48. #link("https://doi.org/10.1038/s41597-020-0386-x")[https://doi.org/10.1038/s41597-020-0386-x]
+ Zheng J, Chu H, Struppa D, Zhang J, Yacoub SM, El-Askary H, et al. Optimal multi-stage arrhythmia classification approach. _Scientific Reports_. 2020;10(1):2898. #link("https://doi.org/10.1038/s41598-020-59821-7")[https://doi.org/10.1038/s41598-020-59821-7]
+ Perez Alday EA, Gu A, Shah AJ, Robichaux C, Wong AKI, Liu C, et al. Classification of 12-lead ECGs: the PhysioNet/Computing in Cardiology Challenge 2020. _Physiological Measurement_. 2020;41(12):124003. #link("https://doi.org/10.1088/1361-6579/abc960")[https://doi.org/10.1088/1361-6579/abc960]
+ Reyna MA, Sadr N, Perez Alday EA, Gu A, Shah AJ, Robichaux C, et al. Issues in the automated classification of multilead ECGs using heterogeneous labels and populations. _Physiological Measurement_. 2022;43(8):084001. #link("https://doi.org/10.1088/1361-6579/ac79fd")[https://doi.org/10.1088/1361-6579/ac79fd]
+ Gow B, Pollard T, Nathanson LA, Johnson A, Moody B, Fernandes C, et al. MIMIC-IV-ECG: Diagnostic Electrocardiogram Matched Subset (version 1.0). _PhysioNet_. 2023. #link("https://doi.org/10.13026/4nqg-sb35")[https://doi.org/10.13026/4nqg-sb35]
+ Mehari T, Strodthoff N. Self-supervised representation learning from 12-lead ECG data. _Computers in Biology and Medicine_. 2022;141:105114. #link("https://doi.org/10.1016/j.compbiomed.2021.105114")[https://doi.org/10.1016/j.compbiomed.2021.105114]
+ Kim S. Learning general representation of 12-lead ECG with a joint-embedding predictive architecture. _Neural Networks_. 2027;205:109334. #link("https://doi.org/10.1016/j.neunet.2026.109334")[https://doi.org/10.1016/j.neunet.2026.109334]
+ McKeen K, Masood S, Toma A, Rubin B, Wang B. ECG-FM: an open electrocardiogram foundation model. _JAMIA Open_. 2025;8(5):ooaf122. #link("https://doi.org/10.1093/jamiaopen/ooaf122")[https://doi.org/10.1093/jamiaopen/ooaf122]
+ Al-Masud MA, Lopez Alcaraz JM, Strodthoff N. Benchmarking ECG Foundational Models: A Reality Check Across Clinical Tasks. _International Conference on Learning Representations (ICLR)_. 2026. arXiv:2509.25095.
+ Ballas A, Diou C. A domain generalization approach for out-of-distribution 12-lead ECG classification with convolutional neural networks. In: _2022 IEEE Eighth International Conference on Big Data Computing Service and Applications (BigDataService)_. 2022:9–13. #link("https://doi.org/10.1109/bigdataservice55688.2022.00009")[https://doi.org/10.1109/bigdataservice55688.2022.00009]
+ He T, Zhang Z, Zhang H, Zhang Z, Xie J, Li M. Bag of tricks for image classification with convolutional neural networks. In: _2019 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)_. 2019:558–567. #link("https://doi.org/10.1109/CVPR.2019.00065")[https://doi.org/10.1109/CVPR.2019.00065]
+ Ismail Fawaz H, Lucas B, Forestier G, Pelletier C, Schmidt DF, Weber J, et al. InceptionTime: finding AlexNet for time series classification. _Data Mining and Knowledge Discovery_. 2020;34(6):1936–1962. #link("https://doi.org/10.1007/s10618-020-00710-y")[https://doi.org/10.1007/s10618-020-00710-y]
+ Van Calster B, McLernon DJ, van Smeden M, Wynants L, Steyerberg EW. Calibration: the Achilles heel of predictive analytics. _BMC Medicine_. 2019;17(1):230. #link("https://doi.org/10.1186/s12916-019-1466-7")[https://doi.org/10.1186/s12916-019-1466-7]
+ Guo C, Pleiss G, Sun Y, Weinberger KQ. On calibration of modern neural networks. In: _Proceedings of the 34th International Conference on Machine Learning (ICML)_, PMLR. 2017;70:1321–1330.
+ Saerens M, Latinne P, Decaestecker C. Adjusting the outputs of a classifier to new a priori probabilities: a simple procedure. _Neural Computation_. 2002;14(1):21–41. #link("https://doi.org/10.1162/089976602753284446")[https://doi.org/10.1162/089976602753284446]
+ Li Y, Wang N, Shi J, Hou X, Liu J. Adaptive batch normalization for practical domain adaptation. _Pattern Recognition_. 2018;80:109–117. #link("https://doi.org/10.1016/j.patcog.2018.03.005")[https://doi.org/10.1016/j.patcog.2018.03.005]
+ Alexandari A, Kundaje A, Shrikumar A. Maximum likelihood with bias-corrected calibration is hard-to-beat at label shift adaptation. In: _Proceedings of the 37th International Conference on Machine Learning (ICML)_, PMLR. 2020;119:222–232.
+ Hu EJ, Shen Y, Wallis P, Allen-Zhu Z, Li Y, Wang S, et al. LoRA: low-rank adaptation of large language models. _International Conference on Learning Representations (ICLR)_. 2022. arXiv:2106.09685.
+ Vickers AJ, Elkin EB. Decision curve analysis: a novel method for evaluating prediction models. _Medical Decision Making_. 2006;26(6):565–574. #link("https://doi.org/10.1177/0272989X06295361")[https://doi.org/10.1177/0272989X06295361]
+ Holm S. A simple sequentially rejective multiple test procedure. _Scandinavian Journal of Statistics_. 1979;6(2):65–70.
+ Kusumoto FM, Schoenfeld MH, Barrett C, Edgerton JR, Ellenbogen KA, Gold MR, et al. 2018 ACC/AHA/HRS guideline on the evaluation and management of patients with bradycardia and cardiac conduction delay: a report of the American College of Cardiology/American Heart Association Task Force on Clinical Practice Guidelines and the Heart Rhythm Society. _Circulation_. 2019;140(8):e382–e482. #link("https://doi.org/10.1161/CIR.0000000000000628")[https://doi.org/10.1161/CIR.0000000000000628]
+ Collins GS, Moons KGM, Dhiman P, Riley RD, Beam AL, Van Calster B, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. _BMJ_. 2024;385:e078378. #link("https://doi.org/10.1136/bmj-2023-078378")[https://doi.org/10.1136/bmj-2023-078378]
+ Wagner P, Strodthoff N, Bousseljot RD, Samek W, Schaeffter T. PTB-XL, a large publicly available electrocardiography dataset (version 1.0.3). _PhysioNet_. 2022. #link("https://doi.org/10.13026/kfzx-aw45")[https://doi.org/10.13026/kfzx-aw45]
+ Zheng J, Guo H, Chu H. A large scale 12-lead electrocardiogram database for arrhythmia study (version 1.0.0). _PhysioNet_. 2022. #link("https://doi.org/10.13026/wgex-er52")[https://doi.org/10.13026/wgex-er52]
+ Reyna M, Sadr N, Gu A, Perez Alday EA, Liu C, Seyedi S, et al. Will Two Do? Varying Dimensions in Electrocardiography: The PhysioNet/Computing in Cardiology Challenge 2021 (version 1.0.3). _PhysioNet_. 2022. #link("https://doi.org/10.13026/34va-7q14")[https://doi.org/10.13026/34va-7q14]
+ Xie C, McCullum L, Johnson A, Pollard T, Gow B, Moody B. Waveform Database Software Package (WFDB) for Python (version 4.1.0). _PhysioNet_. 2023. #link("https://doi.org/10.13026/9njx-6322")[https://doi.org/10.13026/9njx-6322]
+ Resende É. ecg-shift: cross-hospital 12-lead ECG distribution shift, label-budgeted adaptation, and wfdb v7 FLAC storage validation (version 1.0.0). _Zenodo_. 2027. #link("https://doi.org/10.5281/zenodo.25852878")[https://doi.org/10.5281/zenodo.25852878]
