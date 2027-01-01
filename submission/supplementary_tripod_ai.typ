// Supplementary Material PDF: Official 27-Item TRIPOD+AI Checklist, Cryptographic Checkpoint Inventory, Gate 2 Audit Trail & Supplementary Figures
// Compile from repo root via:
//   uv run --no-project --with typst python -c 'import typst; typst.compile("submission/supplementary_tripod_ai.typ", output="submission/supplementary_tripod_ai.pdf", root=".")'

#let accent = rgb("#1B365D")
#let muted = rgb("#4A5568")
#let rule_gray = rgb("#CBD5E0")
#let soft_bg = rgb("#F7FAFC")

#set document(
  title: "Supplementary Material — TRIPOD+AI 27-Item Checklist, Cryptographic Provenance, and Supplementary Figures (ecg-shift)",
  author: "Éverton Resende",
)

#set page(
  paper: "a4",
  margin: (top: 1.9cm, bottom: 1.9cm, left: 1.8cm, right: 1.8cm),
  header: context {
    if counter(page).get().first() > 1 [
      #set text(font: "DejaVu Sans", size: 7.5pt, fill: muted)
      #grid(
        columns: (1fr, auto),
        align: (left, right),
        [Supplementary Material — Resende (2027), ecg-shift],
        [TRIPOD+AI (27 Items) & Cryptographic Provenance],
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
      [Page S#counter(page).display("1 of 1", both: true)],
    )
  },
)

#set text(font: "Libertinus Serif", size: 9.6pt, lang: "en", fill: rgb("#1A202C"))
#set par(leading: 0.56em, justify: true, spacing: 0.68em)

#show heading.where(level: 1): it => {
  v(0.85em, weak: true)
  set text(font: "DejaVu Sans", size: 10.6pt, weight: "bold", fill: accent)
  block(breakable: false, [
    #it.body
    #v(-0.45em)
    #line(length: 100%, stroke: 0.6pt + rule_gray)
  ])
  v(0.3em, weak: true)
}

#show heading.where(level: 2): it => {
  v(0.75em, weak: true)
  set text(font: "DejaVu Sans", size: 9.2pt, weight: "bold", fill: rgb("#2D3748"))
  set par(leading: 0.50em, justify: false)
  block(breakable: false, below: 0.42em, it.body)
}

#show link: set text(fill: rgb("#1E4E8C"))
#show figure.where(kind: table): set figure.caption(position: top)
#show figure.caption: it => {
  set text(font: "DejaVu Sans", size: 8.0pt, fill: rgb("#2D3748"))
  set par(leading: 0.5em, justify: true)
  block(width: 100%, [#strong(it.supplement + " " + context it.counter.display(it.numbering) + ".") #it.body])
}

#let booktable(columns: (), align: auto, header: (), rows: (), text_size: 7.0pt, pad_y: 2.8pt, raw_size: 6.3pt) = {
  set text(font: "DejaVu Sans", size: text_size)
  show raw: set text(size: raw_size)
  set par(leading: 0.42em, justify: false)
  table(
    columns: columns,
    align: align,
    inset: (x: 3.6pt, y: pad_y),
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

// Helper to render 64-character SHA-256 digests cleanly across two 32-char lines at legible print size (6.0pt)
#let sha256_two_line(a, b) = [
  #raw(a) \ #raw(b)
]

#align(left)[
  #text(font: "DejaVu Sans", size: 8pt, weight: "bold", fill: accent, tracking: 0.08em)[
    SUPPLEMENTARY MATERIAL
  ]
  #v(0.22em)
  #text(font: "DejaVu Sans", size: 12.6pt, weight: "bold", fill: rgb("#0F172A"), hyphenate: false)[
    Characterizing Label-Policy and Acquisition Shifts in Cross-Hospital 12-Lead Electrocardiography Under Strict Label-Budgeted Adaptation
  ]
  #v(0.4em)
  #text(size: 9.0pt, fill: muted)[
    *Author:* Éverton Resende (Independent Researcher, São Paulo, SP, Brazil; ORCID: #link("https://orcid.org/0009-0004-6280-6752")[0009-0004-6280-6752]) \
    *Code & Archive:* #link("https://github.com/evertonresende/ecg-shift")[github.com/evertonresende/ecg-shift] · Zenodo DOI: #link("https://doi.org/10.5281/zenodo.25852878")[10.5281/zenodo.25852878] · Checkpoints: #link("https://huggingface.co/evertonresende/ecg-shift")[huggingface.co/evertonresende/ecg-shift]
  ]
]

#v(0.35em)

= S1. Official 27-Item TRIPOD+AI Reporting Checklist

This checklist maps all *27 official numbered items* of the TRIPOD+AI Statement (Collins et al., _BMJ_ 2024;385:e078378) onto exact sections of the manuscript and verifiable repository artifacts in `ecg-shift`.

#booktable(
  columns: (0.42fr, 2.25fr, 0.95fr, 3.65fr),
  align: (right, left, center, left),
  text_size: 6.7pt,
  pad_y: 2.3pt,
  raw_size: 6.1pt,
  header: ([Item], [Official TRIPOD+AI Section & Item], [Status], [Manuscript Location & Verifiable Artifact]),
  rows: (
    ([*1*], [*Title* (study type, target population, outcomes)], [Partially reported], [Title Page (identifies 12-lead ECG cross-hospital shift & adaptation scope; specific outcomes & retrospective design detailed in Abstract)]),
    ([*2*], [*Abstract* (structured summary, ≤250 words)], [Reported], [Structured Abstract (245 words; Background, Methods, Results, Conclusions)]),
    ([*3*], [*Background* (clinical context, intended non-clinical benchmark role)], [Reported], [Sections 1–2; Non-Clinical Research Notice]),
    ([*4*], [*Objectives* (shift characterization, adaptation ladder, external audit)], [Reported], [Section 1, Section 3.4, `PROTOCOL.md` §1]),
    ([*5*], [*Data* (sources, PhysioNet versions/DOIs, representativeness, licenses)], [Reported], [Section 3.1, Table 1, References [4, 6–10, 28–30]]),
    ([*6*], [*Participants* (hospitals, eligibility, QA exclusions, cohort splits)], [Reported], [Section 3.1, Table 1, `phase1_report.md`, `corrupt_headers_excluded.md`, `ningbo_qa_exclusion_sensitivity.md`]),
    ([*7*], [*Data preparation* (`sig_name` lead selection, physical mV, 250 Hz `resample_poly`, signal QA)], [Reported], [Section 3.2, `src/ecg_shift/data/wfdb_io.py`, `phase0_audit.md`]),
    ([*8*], [*Outcome* (6 ECG targets, SCP/SNOMED mapping, zero-likelihood rhythms, IRBBB/ILBBB exclusion, Ningbo AF mask, Chapman LBBB audit)], [Reported], [Sections 3.1–3.2, 4.1; `src/ecg_shift/cohort/labels.py`]),
    ([*9*], [*Predictors* (8 independent leads I, II, V1–V6, 10 s at 250 Hz, mV, zero z-scoring)], [Reported], [Section 3.2, `PROTOCOL.md` §2]),
    ([*10*], [*Sample size* (cohort size rationale; no prospective a priori power calculation)], [Reported (fixed cohorts)], [Section 3.1, Table 1, Section 6 (all QA-valid records in 4 public PhysioNet cohorts + 5,000-subject MIMIC-IV-ECG sample; precision via cluster bootstrap 95% CIs)]),
    ([*11*], [*Missing data* (waveform QA exclusions, missing age/sex, 44.0% unannotated G12EC rhythms)], [Reported], [Sections 3.1–3.2, 4.3, 4.4, 6 (1,659 QA exclusions; 132 missing ages; 22 unknown sex; `age_band=Unknown` excluded from fairness claims; G12EC rhythm-slice audit)]),
    ([*12*], [*Analytical methods* (architectures, L0–L5 ladder, Gate 2 lock, paired bootstrap & Holm-Bonferroni)], [Reported], [Sections 3.3–3.4, `src/ecg_shift/models/`, `src/ecg_shift/training/`, `configs/frozen_g12ec.yaml`]),
    ([*13*], [*Class imbalance* (natural prevalence handling vs. prior-shift adjustment)], [Reported], [Sections 3.2–3.3 (`BCEWithLogitsLoss` at natural site prevalence, no synthetic oversampling; prior shift handled via L1 EM and L2 BCTS)]),
    ([*14*], [*Fairness* (sex and age-band < 50, 50–69, ≥70 audit methodology)], [Reported], [Sections 3.4, 4.4, Figure 5, `demographic_subgroup_fairness.md`]),
    ([*15*], [*Model output* (calibrated probabilities, fixed _p_≥0.5 inside _N_, DCA thresholds, OOF ROC outside _N_)], [Reported], [Sections 3.4, 4.4, Table 3, `src/ecg_shift/evaluation/clinical.py`]),
    ([*16*], [*Training vs. evaluation data* (SB cutoff shift, AF/AFL & LAFB/LPFB discrepancies, spectral & SSL exposure differences)], [Reported], [Sections 3.1–3.2, 4.1, Table 1, `xqrs_hr_by_rhythm.md`, `welch_psd_summary.md`]),
    ([*17*], [*Ethical approval* (public de-identified PhysioNet data, no individual ages >89, IRB/consent waiver)], [Reported], [Section 3.1, Declarations (_Ethics Approval and Informed Consent_)]),
    ([*18*], [*Open science practices* (funding, competing interests, Gate 2 lock + deviations, MIT code, CC BY 4.0 weights, Zenodo DOI, AI disclosure)], [Reported], [Sections 3.4, 6, Declarations, Sections S2–S3 below, `LICENSE`, `CITATION.cff`]),
    ([*19*], [*Patient and public involvement* (involvement in design, conduct, or dissemination)], [N/A — stated], [Section 3.1 & Declarations (explicitly stated: no patients or members of the public were involved in this secondary retrospective benchmark)]),
    ([*20*], [*Participants* (flow, QA counts, Table 1 demographics/prevalences, pairwise SMDs)], [Reported], [Table 1, Section 3.1, `table1_cohorts_qa_valid.md`, `table1_cohorts.md`]),
    ([*21*], [*Model development* (sample counts & replicate design: _K_=5/5/3 Chapman/G12EC, _K_=3/3/1 Ningbo, _S_=3 seeds)], [Reported], [Sections 3.1, 3.3, 4.2–4.3, 4.5; `phase3_replicates.md`, `phase4_g12ec_replicates.md`, `phase5b_multiseed_runs.csv`]),
    ([*22*], [*Model specification* (architectures, parameter counts, SHA-256 checkpoints, HF access gate)], [Reported], [Section 3.3, Declarations, Tables S1A–S1B below, `source_checkpoints_model_card.md`]),
    ([*23*], [*Model performance* (AUROC/AUPRC/Brier/|CITL|/Slope/ECE, per-class decomposition, DCA, sensitivity slices, fairness 95% CIs)], [Reported], [Sections 4.2–4.5, Tables 2–4, Figures 2–7, Supplementary Figures S1–S2]),
    ([*24*], [*Model updating* (structured L1–L5 recalibration/adaptation ladder & Fair L5 ES+BCTS ablation)], [Reported], [Sections 4.2–4.5, Tables 2–4, Figures 2–4, 6–7]),
    ([*25*], [*Interpretation* (calibration collapse, tiered L2→L3→L4 workflow, relation to literature)], [Reported], [Section 5, Section 2]),
    ([*26*], [*Limitations* (upstream G12EC history, no spectral ablation, 44.0% unannotated G12EC rhythms, post-freeze deviations, record-level IDs, adult predominance)], [Reported], [Section 6 (8 explicit limitations)]),
    ([*27*], [*Implications / Usability* (non-clinical notice, QA/lead-name enforcement, mandatory recalibration, next steps)], [Reported], [Non-Clinical Research Notice, Sections 5 & 7, `source_checkpoints_model_card.md`]),
  ),
)

#v(0.8em)

= S2. Cryptographic Source Checkpoint Inventory

All source checkpoints were trained strictly on PTB-XL 1.0.3 folds 1–8 (_n_ = 17,417, early-stopped on fold 9 _n_ = 2,183) with zero MIMIC-IV-ECG (ODbL v1.0) exposure. Six verified CC BY 4.0 `.safetensors` checkpoints (with downstream ECG-JEPA weights preserving upstream MIT attribution to `sehunfromdaegu/ECG_JEPA`, Copyright (c) 2024 Sehun Kim) are openly hosted on Hugging Face at #link("https://huggingface.co/evertonresende/ecg-shift")[evertonresende/ecg-shift] (pinned commit `b15d47dffde9e799cd3120a35edd9452510780d9`, verified against `SHA256SUMS.txt` and remote LFS SHA-256) under an automated one-click non-clinical acknowledgment gate (requiring a Hugging Face token for programmatic downloads).

== Table S1A. Hosted CC BY 4.0 Source Checkpoints (6 Verified `.safetensors` Files)

#booktable(
  columns: (3.15fr, 1.15fr, 0.42fr, 0.56fr, 0.88fr, 2.34fr),
  align: (left, left, right, right, right, left),
  text_size: 6.5pt,
  pad_y: 2.8pt,
  raw_size: 6.0pt,
  header: ([Artifact Filename], [Architecture], [Seed], [Val AUC], [Size (B)], [Verified SHA-256 (2 lines)]),
  rows: (
    ([`ecg_jepa_ft_ptbxl.safetensors`], [ECG-JEPA FT], [42], [0.9872], [341,533,320], sha256_two_line("c16201d68e4a14da399c2892a08a1cef", "03181eac04e415a5db2e31f01bed8026")),
    ([`ecg_jepa_lp_head_ptbxl.safetensors`#super[∗]], [ECG-JEPA LP head], [42], [0.9869], [18,656], sha256_two_line("9f906e5d24ab774f97a950a048b0272a", "d7ad60c20d896ea0549e4928d7f9db24")),
    ([`xresnet1d101_ptbxl.safetensors`], [XResNet1D101], [42], [0.9874], [132,665,480], sha256_two_line("c2db5aef479735395e66c114868b8029", "516e3175d641ec6834ce8c9684bf3bc0")),
    ([`inceptiontime1d_ptbxl_seed42.safetensors`], [InceptionTime1D], [42], [0.9834], [3,697,296], sha256_two_line("d3825e59b0156856a1a5cbc3e2f8da8f", "e50f21d6a6f4541c9da20c6c37a72d2c")),
    ([`inceptiontime1d_ptbxl_seed137.safetensors`], [InceptionTime1D], [137], [0.9823], [3,697,296], sha256_two_line("e4112da4ea3ca13ddde855f8e36c58d8", "6eb307517e1697bcf6e5a6559ba89d3b")),
    ([`inceptiontime1d_ptbxl_seed2026.safetensors`], [InceptionTime1D], [2026], [0.9832], [3,697,296], sha256_two_line("ba5df2d803c191669de77247973eb068", "56bae45269d1ebe371b433c95803650e")),
  ),
)
#v(0.2em)
#text(font: "DejaVu Sans", size: 6.8pt, fill: muted)[
  #super[∗]Contains only the 4,614-parameter linear classification head; inference requires upstream `multiblock_epoch100.pth` from `sehunfromdaegu/ECG_JEPA` (commit `d937ad2c`, MIT License, Copyright (c) 2024 Sehun Kim, SHA-256 `61334869f905a7d6de32bc573c60024eaf6efba7c35c0e45fc2ea7d52b6ff66e`, not redistributed).
]

== Table S1B. Supplementary Phase 5B Historical Multi-Seed Runs (4 Non-Archived Runs)

Used exclusively in the post-freeze Phase 5B seed-variance study on PTB-XL, Chapman-Shaoxing, and Ningbo (never used in Phases 2–4 or locked G12EC). Per-run metrics and summaries are archived in `reports/tables/phase5b_multiseed_*`; weights are regenerable via `scripts/run_phase5_gpu_mit_upgrades.py` (non-bit-exact across GPU sessions under TF32/AMP/cuDNN).

#booktable(
  columns: (3.15fr, 1.15fr, 0.42fr, 0.56fr, 0.88fr, 2.34fr),
  align: (left, left, right, right, left, left),
  text_size: 6.5pt,
  pad_y: 2.8pt,
  raw_size: 6.0pt,
  header: ([Artifact Filename], [Architecture], [Seed], [Val AUC], [Status], [Historical Run SHA-256 (2 lines)]),
  rows: (
    ([`ecg_jepa_ft_ptbxl_seed137.safetensors`], [ECG-JEPA FT], [137], [0.9879], [Not archived], sha256_two_line("11812cfebcc9aa815e105f872aa75635", "7e8451cfdb6c6e97c33a3bb5564d57be")),
    ([`ecg_jepa_ft_ptbxl_seed2026.safetensors`], [ECG-JEPA FT], [2026], [0.9876], [Not archived], sha256_two_line("cb4658d3caa8b178ea515c5dc2555a7b", "5b5611b7404800293e03c614f56e1a80")),
    ([`xresnet1d101_ptbxl_seed137.safetensors`], [XResNet1D101], [137], [0.9875], [Not archived], sha256_two_line("120a8c04402fe02b1853ec4510e1b64e", "28b9321a20a046f708281734e3750fd4")),
    ([`xresnet1d101_ptbxl_seed2026.safetensors`], [XResNet1D101], [2026], [0.9870], [Not archived], sha256_two_line("c7ee42a35d147079369e032d80327a49", "ea8744681e13e1a1ef465a1fc43c0922")),
  ),
)

#pagebreak()

= S3. Gate 2 Pre-Registration Lock, Post-Freeze Refinements & G12EC Receipt (`receipt_v2`)

Single-pass execution completed on `2026-12-29T05:32:57Z` (`NVIDIA L4`, `11,761.45 s`, `114` replicates, `10,277 / 10,344` QA-valid G12EC records, status `UNMODIFIED_NO_NEW_FORWARD_PASS`). Two post-freeze audit notes from `reports/tables/phase4_g12ec_audit_receipt_v2.json` are documented explicitly:

- *Post-execution `LabelBudgetLedger` hardening on `L5`:* During the single-pass execution at commit `6f28d7b` (SHA-256 `6ae5cf99...`), `L5 Full FT` trained strictly on the disjoint `N = pool` adaptation split (`draw.adapt_ids`) with zero holdout labels read, but instantiated `LabelBudgetLedger(budget_n=None)`. Commit `17d02bf` subsequently hardened that call to `budget_n=len(draw.adapt_ids)` (current repo SHA-256 `4ce094ea...`) without re-running `G12EC`.
- *Read-only hypothesis-family separation & bootstrap resolution:* `PROTOCOL.md` froze `H1`–`H4` with `B = 1,000`, Holm-Bonferroni on superiority tests, and one-sided 95% CI lower-bound NI (`> -0.010`), while the initial single-pass output (`phase4_g12ec_hypotheses_holm.csv`) computed 8 rows including `L4_vs_L3` (`N=1,024`) and `Jepa_vs_XR` (`pool`). Read-only reanalysis (`scripts/reanalyze_saved_predictions.py`) on immutable saved prediction parquets separated those two extra rows into an independent exploratory family, added an exact margin-shifted NI p-value inside the 6-test primary Holm family, and added a `B = 2,500` check; all primary verdicts are strictly invariant across both specifications.

#booktable(
  columns: (3.1fr, 4.1fr),
  align: (left, left),
  text_size: 6.6pt,
  pad_y: 2.6pt,
  raw_size: 6.2pt,
  header: ([Locked / Audited Artifact], [Verified SHA-256 Digest]),
  rows: (
    ([`PROTOCOL.md` (Gate 2 Frozen Protocol)], [`a70e9af8a0af688f8f398b2d143de7c20c7fb660ed6767f87f83b0ca4f0f1674`]),
    ([`configs/frozen_g12ec.yaml`], [`e092cc59772b399a3d77385554bc9754ec93ac517073ab56fe3e564757b472a1`]),
    ([`configs/frozen_g12ec_lock.json`], [`9454e70164d2ad028c36d035aab8e0b619e6e748b700a626384c913a6fe9898f`]),
    ([`scripts/run_phase4_g12ec.py` (`@6f28d7b` single-pass)], [`6ae5cf993c3eb6bf215bdd97da85a0de0a6752786fdd0586c809a56f3cdd67e2`]),
    ([`scripts/run_phase4_g12ec.py` (`@17d02bf` ledger-hardened)], [`4ce094ea0cda076e2cfcb4a602965d447a853fdaa18e64c90762e90d7f96402d`]),
    ([`scripts/reanalyze_saved_predictions.py`], [`01337e189b543c6095052ebf4f43103f0c6b58ae896fb1c68bbc577492917128`]),
    ([`phase4_g12ec_hypotheses_holm.csv` (original 8-row `B=1000`)], [`f3306b59eb4b94484d04520eb7e36937b4d3c750ccf8c67f25ce401b7867288d`]),
    ([`g12ec_primary_preregistered_hypotheses.csv`], [`294bfec0834cce110a76848e6233a1abb82b7dacad2836d30373586330daaa72`]),
    ([`g12ec_exploratory_comparisons.csv`], [`b4b674377ad1437924038febcb0b2de6bee61fbf91114c1c9bb85dd90a108633`]),
    ([`phase4_g12ec_ladder_summary.csv`], [`d660156bc1a4fb37f7d5721da432770e54e76817114fedf1df10a436bf25c231`]),
    ([`clinical_decision_curves.csv`], [`f00069a47c2ce5d4165db8d47f0371806c48733324245800180d24131e3b892a`]),
    ([`clinical_operating_points.csv`], [`01ccea77287e334736473d356141f523ebe7089bf9ff0c5d6b8db2d47bc73f86`]),
    ([`demographic_subgroup_fairness.csv`], [`a9fec51196ca9e733751a21d1bbc3db7be10ab68e29f4b21b26605d1532017f7`]),
  ),
)

#pagebreak()

= S4. Supplementary Figures

#figure(
  image("../reports/figures/welch_psd_by_site.png", width: 100%),
  supplement: "Supplementary Figure",
  numbering: "S1",
  caption: [Cross-hospital 12-lead ECG Welch power spectral density audit across 2,293 QA-clean 500 Hz recordings from all five PhysioNet cohorts (PTB-XL, Chapman-Shaoxing, Ningbo, G12EC, and MIMIC-IV-ECG), illustrating heterogeneous regional mains interference (50 Hz peaks in 23.60% Chapman, 18.84% Ningbo, 6.20% PTB-XL, and 16.33% G12EC; 60 Hz peaks in 27.67% G12EC and 8.50% MIMIC-IV-ECG) and MIMIC-IV-ECG's 60 Hz notch and 150–250 Hz quantization floor.],
)

#v(0.8em)

#figure(
  image("../reports/figures/phase4_g12ec_reliability.png", width: 92%),
  supplement: "Supplementary Figure",
  numbering: "S1",
  caption: [Locked single-pass G12EC reliability diagrams across adaptation rungs (L0 through L4 Arm S, pooled across _K_ = 3 replicates), illustrating severe zero-shot probability under-prediction on Sinus Bradycardia and progressive calibration restoration under L2 BCTS, L3 Linear, and L4 Arm S.],
)
