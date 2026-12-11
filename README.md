# The-Financial-Sentenneal
Financial Analysus Auditing and Forensic analysis of Annual Reports
# The Financial Sentinel — Forensic Financial Analysis Pipeline

**The Financial Sentinel** is a multi-stage financial forensics framework combining deterministic accounting/forensic scoring with local LLM-assisted qualitative audit and footnote review. It is designed to run on **Google Colab (T4 GPU)** with **Google Drive** persistence and structured JSON outputs.

---

## Repository Structure

```text
The-Financial-Sentenneal/
├── README.md
├── Financial Sentinel v1 Clean Test.ipynb   # v1 clean test notebook
├── Financial_Sentinel_Prototype.ipynb        # Early prototype notebook
├── Financial Sentinel Prototype Run R...     # Prototype run record
└── Version2/
    ├── Financial_Sentinel_v2_Pipeline.ipynb
    ├── universal_pdf_extractor_v2.py
    ├── deterministic_forensic_engine_v2.py
    └── forensic_llm_analyzer_v2.py
```

---

## Version 1 (v1) — Baseline & Clean Test

[`Financial Sentinel v1 Clean Test.ipynb`](./Financial%20Sentinel%20v1%20Clean%20Test.ipynb) establishes the initial workflow for extracting annual report material, computing baseline financial/forensic indicators, and running structured LLM forensic checks in a Colab notebook.

### Key Characteristics of v1
* **Notebook-first workflow:** Self-contained Colab execution steps for testing PDF extraction, ratio/forensic checks, and LLM evaluation.
* **Initial multi-year benchmark focus:** Designed and tested around multi-year annual report analysis.
* **Baseline schema & prompting:** Early structured prompt and output format evaluating accounting red flags, cash flow quality, and footnote disclosures.

---

## Version 2 (v2) — Modular Pipeline & T4 Optimization

[`Version2/`](./Version2/) refactors the pipeline into modular Python components paired with a clean Colab notebook ([`Financial_Sentinel_v2_Pipeline.ipynb`](./Version2/Financial_Sentinel_v2_Pipeline.ipynb)) and Google Drive persistence.

### V2 Architecture (3-Step Pipeline + Notebook)
1. **[`universal_pdf_extractor_v2.py`](./Version2/universal_pdf_extractor_v2.py)**
   * Parses PDFs with `pdfplumber` and validates outputs using `pydantic` (`ExtractedReportBundle`, `AuditorReportSections`, `ExtractedTableBlock`).
   * Detects report sections (Auditor's Report, CARO annexure, Balance Sheet, P&L, Cash Flow, Accounting Policies, Related Party disclosures, Contingent Liabilities).
   * Extracts auditor sections (opinion/basis, Key Audit Matters, Emphasis of Matter, CARO/controls) and targeted forensic note excerpts (audit trail/ERP, inventory policy, CWIP/capitalization, depreciation/useful life, job work/revenue recognition, contingent guarantees, related party advances, restricted cash).
2. **[`deterministic_forensic_engine_v2.py`](./Version2/deterministic_forensic_engine_v2.py)**
   * Uses `pydantic` models (`FinancialYearData`, `MarketValuationInputs`, `YearlyRatios`, `BeneishMScoreResult`, `PiotroskiFScoreResult`, `DeterministicAnalysisOutput`).
   * **Multi-year JSON store (`years_store.json`):** `load_years_from_json` and `save_years_to_json` remove hardcoded year variables (`FY24`/`FY25`) so you can add or update fiscal years in JSON.
   * **Automatic sorting & deduplication:** `sort_and_deduplicate_years` sorts fiscal years chronologically and deduplicates entries cleanly.
   * **Quantitative & forensic scoring:** Computes profitability, efficiency, liquidity, leverage, cash flow, and valuation ratios, cumulative `CFO / PAT` cash-conversion flags, **Beneish M-Score** (8 variables + risk zone), and **Piotroski F-Score** (9 criteria + health band).
3. **[`forensic_llm_analyzer_v2.py`](./Version2/forensic_llm_analyzer_v2.py)**
   * Builds a structured prompt (`build_forensic_prompt`) combining deterministic metrics, Auditor/CARO excerpts, and forensic footnote excerpts across **11 forensic dimensions**.
   * Runs `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` via `make_hf_llm_callable` using **4-bit quantization (`bitsandbytes` NF4)** for T4 GPU memory efficiency.
   * Strips `<think>...</think>` reasoning blocks, extracts JSON, and validates against `ForensicReportOutput` (`company_name`, `auditor_opinion_summary`, `between_the_lines_observations`, `flags`).
4. **[`Financial_Sentinel_v2_Pipeline.ipynb`](./Version2/Financial_Sentinel_v2_Pipeline.ipynb)**
   * Orchestrates environment setup, CUDA/T4 verification, Google Drive mounting (`/content/drive/MyDrive/financial_sentinel_v2`), module generation/backup, PDF bundle export (`*_bundle.json`), `years_store.json` deterministic execution, and final forensic report export (`*_forensic_report_v2.json`).

---

## Quick Start (Google Colab — T4 GPU)

1. Open [`Version2/Financial_Sentinel_v2_Pipeline.ipynb`](./Version2/Financial_Sentinel_v2_Pipeline.ipynb) in **Google Colab**.
2. Set runtime accelerator to **T4 GPU** (`Runtime` → `Change runtime type` → `T4 GPU`).
3. Run **Steps 1–4** to install dependencies (`pdfplumber`, `pydantic`, `transformers`, `accelerate`, `bitsandbytes`), mount Google Drive, and write/sync the module files.
4. Set `PDF_PATH` in **Step 5** (or enable `USE_UPLOAD = True`) to extract your annual report PDF and save `*_bundle.json` to Google Drive.
5. Maintain fiscal years in `years_store.json` and run **Step 6** for deterministic ratios, Beneish M-Score, and Piotroski F-Score.
6. Run **Step 7** to generate and save `*_forensic_report_v2.json` using 4-bit `DeepSeek-R1-Distill-Qwen-7B`.

---

## Notes & Housekeeping
* **Module naming note:** The standalone files in `Version2/` use `*_v2.py` filenames, while `Financial_Sentinel_v2_Pipeline.ipynb` writes/imports `universal_pdf_extractor.py`, `deterministic_forensic_engine.py`, and `forensic_llm_analyzer.py` during notebook runs.
* **Artifacts:** Keep large source PDFs, `years_store.json`, `*_bundle.json`, and generated report JSONs in Google Drive or ignore them via `.gitignore` rather than committing heavy outputs to Git.
