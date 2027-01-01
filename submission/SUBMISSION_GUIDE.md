# Submission Guide: `medRxiv` Preprint + *Artificial Intelligence in Medicine* (Elsevier, Subscription $0)

This guide walks step-by-step through depositing the preprint on **`medRxiv`** (Step A, ~2–5 days for screening and DOI) and then submitting to ***Artificial Intelligence in Medicine*** (Elsevier, PubMed/MEDLINE Q1 hybrid journal) under the **$0 Subscription** model (Step B).

> **Important Rule — Never Dual-Submit:** Submit to **one** peer-reviewed journal at a time. Posting a preprint on `medRxiv` **before** submitting to Elsevier is explicitly allowed by Elsevier's sharing policy and gives you a citable DOI immediately while peer review proceeds.

---

## Files Included in `submission/`

| File | Purpose | Where to Upload |
| :--- | :--- | :--- |
| `ecg_shift_manuscript.pdf` | Main manuscript PDF (Title Page, Abstract `245` words `<= 250`, text, Tables 1–4, Figures 1–7, mandatory declarations, 32 verified references) | `medRxiv` (Main Manuscript) & Elsevier Editorial Manager (`Manuscript` — *"Your Paper Your Way"*) |
| `supplementary_tripod_ai.pdf` | Official 27-item TRIPOD+AI Checklist, Table S1A/S1B cryptographic SHA-256 checkpoint inventory, Gate 2 & `receipt_v2` audit trail (including post-freeze disclosures), Supplementary Figures S1–S2 | `medRxiv` (Supplementary Material) & Elsevier (`Supplementary Material` / `TRIPOD+AI Checklist`) |
| `highlights.txt` / `highlights.md` | 5 Elsevier Highlights bullets, each verified `<= 85 characters` including spaces (`69–80` text chars / `71–82` including `- `) | Elsevier (`Highlights` file or field) |
| `cover_letter.md` | Plain-text Cover Letter (zero markdown backticks) explicitly selecting **Subscription ($0)** | Elsevier (`Cover Letter` — paste text directly or upload PDF/DOCX) |
| `manuscript_submission.typ` / `supplementary_tripod_ai.typ` | Reproducible Typst sources for both PDFs | Kept in Git repo for instant revisions during peer review |

---

## Step A — Preprint Deposition on `medRxiv` ($0, ~2–5 days)

Portal: `https://submit.medrxiv.org/` (sign in with your ORCID `0009-0004-6280-6752`).

1. **Article Type:** `New Results`
2. **Subject Area (Category):** **`Health Informatics`** *(best fit for clinical AI + cross-hospital distribution shift + calibration + DCA; alternatively `Cardiovascular Medicine` if preferred)*
3. **Manuscript File:** Upload `submission/ecg_shift_manuscript.pdf` (single consolidated PDF with embedded tables and figures — `medRxiv` prefers consolidated PDFs).
4. **Supplementary Material:** Upload `submission/supplementary_tripod_ai.pdf` (label: *Supplementary Material: Official 27-Item TRIPOD+AI Reporting Checklist, Cryptographic Checkpoint Inventory, and Audit Receipt*).
5. **Title:** `Characterizing Label-Policy and Acquisition Shifts in Cross-Hospital 12-Lead Electrocardiography Under Strict Label-Budgeted Adaptation`
6. **Abstract:** Paste the structured Abstract from `reports/manuscript.md` (`245` words including section labels / `241` excluding labels — strictly under the 250-word limit).
7. **Author Metadata:**
   - Name: `Éverton Resende`
   - ORCID: `0009-0004-6280-6752`
   - Email: `contato@evertonresende.com`
   - Affiliation: `Independent Researcher, São Paulo, SP, Brazil`
   - Corresponding Author: `Yes`
8. **Mandatory `medRxiv` Screening Declarations (critical for fast screening approval):**
   - **Clinical Trial?** `No` (secondary retrospective benchmark on public datasets).
   - **Ethics / IRB Statement:** Paste directly from the manuscript's *Ethics Approval and Informed Consent* section:
     > *This study is a secondary retrospective analysis of five publicly available, fully de-identified PhysioNet 12-lead ECG datasets (PTB-XL 1.0.3, ecg-arrhythmia 1.0.0, challenge-2021 1.0.3, and MIMIC-IV-ECG 1.0). No new human participants were recruited, no identifiable patient information or individual ages >89 years are disclosed, no patients or members of the public were involved in study design or conduct, and no prospective clinical intervention was performed; therefore, additional IRB approval and informed consent were not required.*
   - **Patient Privacy / Identifiable Info Confirmation:** Confirm that **no** patient identifiers, dates of birth, or individual ages `> 89` appear anywhere in the text, tables, or figures.
   - **Funding Statement:** `This research received no external funding from public, commercial, or not-for-profit agencies.`
   - **Competing Interests Statement:** `The author declares no competing financial or non-financial interests within the past 36 months. This work was conducted independently.`
   - **Data Availability:** `All data used in this study are publicly available via PhysioNet (PTB-XL 1.0.3: 10.13026/kfzx-aw45; ecg-arrhythmia 1.0.0: 10.13026/wgex-er52; challenge-2021 1.0.3: 10.13026/34va-7q14; MIMIC-IV-ECG 1.0: 10.13026/4nqg-sb35). Code, audit tables, and checkpoints are openly available at https://github.com/evertonresende/ecg-shift (Zenodo DOI: 10.5281/zenodo.25852878) and https://huggingface.co/evertonresende/ecg-shift (automated one-click non-clinical research acknowledgment gate).`
   - **License:** **`CC-BY 4.0`** (matches your Hugging Face weights and Zenodo metadata, and is compatible with Elsevier subscription publishing).
9. **After `medRxiv` clears (~2–5 days):** Copy your new `medRxiv` DOI (`10.1101/2027.XX.XX.XXXXXXXX`), update the placeholder line in `submission/cover_letter.md`, link it on your ORCID/GitHub/portfolio, and proceed immediately to Step B.

---

## Step B — Peer-Reviewed PubMed Submission to *Artificial Intelligence in Medicine* (Elsevier, $0 Subscription)

Journal homepage: `https://www.sciencedirect.com/journal/artificial-intelligence-in-medicine`  
Submission portal (Editorial Manager): `https://www.editorialmanager.com/aiim/` (sign in via ORCID `0009-0004-6280-6752`).

> **CRITICAL COST GUARDRAIL — SELECT SUBSCRIPTION ($0):**  
> During submission (and again at the Publishing Agreement step after acceptance), Elsevier will ask you to choose between **Gold Open Access (~$3,500+ USD APC)** and **Subscription (no publication fee — $0)**.  
> **Always choose `Subscription` ($0).** Under Elsevier's Subscription policy, you pay **$0** to submit and **$0** to publish, the final article is indexed in **PubMed / MEDLINE**, and your `medRxiv` preprint + MIT GitHub repo + CC BY 4.0 Hugging Face weights remain 100% legally public.

### Step-by-Step Editorial Manager Fields

1. **Article Type:** `Full Length Article` (Original Research)
2. **Attach Files (Elsevier *"Your Paper Your Way"* accepts our PDF directly at first submission):**
   - `Cover Letter`: paste `submission/cover_letter.md` (plain text, zero backticks; fill in your live `medRxiv` DOI first).
   - `Highlights`: upload `submission/highlights.txt` (or paste the 5 lines; all 5 are verified `<= 85 characters` including spaces).
   - `Manuscript`: upload `submission/ecg_shift_manuscript.pdf` (contains Title Page, Structured Abstract, Main Text, Tables 1–4, Figures 1–7, Declarations including *Declaration of Generative AI*, and References).
   - `Declaration of Interest Statement`: *"The author declares no competing financial or non-financial interests within the past 36 months. This work was conducted independently."*
   - `Supplementary Material` (or `e-Component`): upload `submission/supplementary_tripod_ai.pdf` (contains the official 27-item TRIPOD+AI checklist, SHA-256 checkpoint inventory, Gate 2 / `receipt_v2` audit trail, and Supplementary Figures S1–S2).
   - *(Note: If Editorial Manager requires separate Title Page and Manuscript files during upload, we can split `manuscript_submission.typ` into `title_page.pdf` + `manuscript_body.pdf` in 30 seconds — *Artificial Intelligence in Medicine* uses single-anonymous review, so no anonymization is required.)*
3. **Classifications / Keywords:**
   - Keywords (6): `12-lead electrocardiography`; `cross-hospital distribution shift`; `label-policy shift`; `probability calibration`; `decision curve analysis`; `parameter-efficient fine-tuning`.
4. **Additional Information / Questionnaires:**
   - **Preprint posted?** `Yes` → paste your `medRxiv` DOI (`10.1101/...`).
   - **Generative AI disclosure?** `Yes` → confirm the exact statement in the manuscript (*Declaration of Generative AI and AI-assisted technologies in the writing process*).
   - **Data & Code availability?** Paste the GitHub, Zenodo DOI (`10.5281/zenodo.25852878`), and Hugging Face URLs.
   - **Suggested Reviewers (optional, if requested):** Suggest 3–4 independent domain experts with no personal/institutional conflict (for example, authors of `PTB-XL` / `ECG-FM` / PhysioNet ECG benchmarks — using their public institutional emails from published papers).
5. **Build PDF & Approve Submission:** Inspect Editorial Manager's merged submission PDF carefully, confirm every figure and table renders sharply, and click **Approve Submission**.

---

## Step C — Sequential Fallback Venues (Only If Rejected — Never Simultaneously!)

If *Artificial Intelligence in Medicine* declines the manuscript, incorporate any editorial/reviewer feedback and submit sequentially (one journal at a time) to these PubMed-indexed Elsevier hybrid **$0 Subscription** alternatives:

1. **Plan B:** ***Journal of Biomedical Informatics*** (Elsevier, Q1 PubMed/MEDLINE, hybrid **$0 Subscription** — strong fit for rigorous biomedical evaluation methodology and clinical data auditing).
2. **Plan C:** ***Computers in Biology and Medicine*** (Elsevier, Q1 PubMed/MEDLINE, hybrid **$0 Subscription** — extensive track record publishing 12-lead ECG deep learning studies, including Mehari & Strodthoff [11]).
