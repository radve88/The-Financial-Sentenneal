import re
from typing import Dict, List, Optional
import pdfplumber
from pydantic import BaseModel, Field


class ExtractedTableBlock(BaseModel):
    page_number: int = Field(..., ge=1)
    table_index: int = Field(..., ge=0)
    section_hint: str = "unclassified"
    rows: List[List[Optional[str]]]


class AuditorReportSections(BaseModel):
    pages_found: List[int] = Field(default_factory=list)
    opinion_and_basis: List[str] = Field(default_factory=list)
    key_audit_matters: List[str] = Field(default_factory=list)
    emphasis_of_matter: List[str] = Field(default_factory=list)
    caro_and_controls: List[str] = Field(default_factory=list)
    raw_auditor_pages: Dict[int, str] = Field(default_factory=dict)


class ExtractedReportBundle(BaseModel):
    source_file: str
    total_pages: int
    statement_type_hint: str = "unknown"
    section_pages: Dict[str, List[int]] = Field(default_factory=dict)
    auditor_report: AuditorReportSections = Field(default_factory=AuditorReportSections)
    tables: List[ExtractedTableBlock] = Field(default_factory=list)
    forensic_note_excerpts: Dict[str, List[str]] = Field(default_factory=dict)


SECTION_PATTERNS: Dict[str, str] = {
    "auditor_report": r"\bindependent auditor'?s? report\b|\breport of independent registered public accounting firm\b",
    "caro_annexure": r"\bannexure\b.*\bcaro\b|\bcompanies \(auditor'?s? report\) order\b",
    "balance_sheet": r"\bbalance sheet\b|\bstatement of financial position\b",
    "profit_and_loss": r"\bstatement of profit and loss\b|\bincome statement\b|\bconsolidated statement of operations\b",
    "cash_flow": r"\bcash flow statement\b|\bstatement of cash flows\b",
    "accounting_policies": r"\bsignificant accounting policies\b|\bmaterial accounting policies\b",
    "related_party": r"\brelated party disclosures?\b|\brelated party transactions?\b",
    "contingent_liabilities": r"\bcontingent liabilities\b|\bcommitments and contingencies\b",
}

FORENSIC_TEXT_PATTERNS: Dict[str, str] = {
    "audit_trail_erp": r"\baudit trail\b|\bedit log\b|\baccounting software\b|\berp\b",
    "inventory_policy": r"\binventory\b.*\b(fifo|weighted average|lifo|obsolete|slow[- ]moving|net realisable value)\b",
    "capitalization_cwip": r"\bcapital work[- ]in[- ]progress\b|\bcwip\b|\bintangible assets under development\b|\bcapitalis",
    "depreciation_life": r"\buseful life\b|\bwritten down value\b|\bstraight[- ]line\b|\bdepreciation\b",
    "revenue_job_work": r"\bjob work\b|\bconversion charges?\b|\bprincipal vs\.? agent\b|\bbill[- ]and[- ]hold\b",
    "contingent_guarantees": r"\bcontingent liabilit\w*\b|\bcorporate guarantee\w*\b|\btax demand\w*\b",
    "related_party_advances": r"\brelated party\b|\bloans?\b.*\badvance\w*\b|\broyalt\w*\b",
    "cash_restrictions": r"\bearmarked\b|\bmargin money\b|\brestricted cash\b|\bbank balance\w*\b",
}


def _extract_matching_blocks(text: str, pattern: str, window: int = 450) -> List[str]:
    snippets: List[str] = []
    for match in re.finditer(pattern, text, flags=re.IGNORECASE | re.DOTALL):
        start = max(0, match.start() - 120)
        end = min(len(text), match.end() + window)
        snippet = re.sub(r"\s+", " ", text[start:end]).strip()
        if snippet and snippet not in snippets:
            snippets.append(snippet)
    return snippets


def _detect_statement_type(full_text_sample: str) -> str:
    has_cons = bool(re.search(r"\bconsolidated\b", full_text_sample, re.IGNORECASE))
    has_std = bool(re.search(r"\bstandalone\b", full_text_sample, re.IGNORECASE))
    if has_cons and has_std:
        return "consolidated_and_standalone"
    if has_cons:
        return "consolidated"
    if has_std:
        return "standalone"
    return "unknown"


def extract_annual_report_pdf(
    pdf_path: str,
    max_tables_per_page: int = 10,
) -> ExtractedReportBundle:
    section_pages: Dict[str, List[int]] = {k: [] for k in SECTION_PATTERNS}
    forensic_excerpts: Dict[str, List[str]] = {k: [] for k in FORENSIC_TEXT_PATTERNS}
    tables: List[ExtractedTableBlock] = []

    opinion_blocks: List[str] = []
    kam_blocks: List[str] = []
    eom_blocks: List[str] = []
    caro_blocks: List[str] = []
    raw_auditor_pages: Dict[int, str] = {}
    auditor_pages: List[int] = []

    sample_chunks: List[str] = []

    with pdfplumber.open(pdf_path) as pdf:
        total_pages = len(pdf.pages)

        for idx, page in enumerate(pdf.pages):
            page_num = idx + 1
            text = page.extract_text() or ""
            if not text.strip():
                continue

            if len(sample_chunks) < 15:
                sample_chunks.append(text[:1500])

            matched_sections_on_page: List[str] = []
            for sec_name, pat in SECTION_PATTERNS.items():
                if re.search(pat, text, flags=re.IGNORECASE):
                    section_pages[sec_name].append(page_num)
                    matched_sections_on_page.append(sec_name)

            is_auditor_page = (
                "auditor_report" in matched_sections_on_page
                or "caro_annexure" in matched_sections_on_page
                or bool(re.search(r"\bkey audit matters?\b|\bemphasis of matter\b|\bbasis for opinion\b", text, re.IGNORECASE))
            )

            if is_auditor_page:
                auditor_pages.append(page_num)
                raw_auditor_pages[page_num] = text
                opinion_blocks.extend(_extract_matching_blocks(text, r"\b(opinion|basis for opinion)\b", window=600))
                kam_blocks.extend(_extract_matching_blocks(text, r"\bkey audit matters?\b", window=700))
                eom_blocks.extend(_extract_matching_blocks(text, r"\bemphasis of matter\b", window=600))
                caro_blocks.extend(_extract_matching_blocks(text, r"\b(audit trail|edit log|inventory|related party|statutory dues|caro)\b", window=500))

            for f_key, f_pat in FORENSIC_TEXT_PATTERNS.items():
                hits = _extract_matching_blocks(text, f_pat, window=450)
                for h in hits:
                    if h not in forensic_excerpts[f_key]:
                        forensic_excerpts[f_key].append(h)

            section_hint = matched_sections_on_page[0] if matched_sections_on_page else "general"
            raw_tables = page.extract_tables() or []
            for t_idx, matrix in enumerate(raw_tables[:max_tables_per_page]):
                if matrix and any(any(cell and str(cell).strip() for cell in row) for row in matrix):
                    tables.append(
                        ExtractedTableBlock(
                            page_number=page_num,
                            table_index=t_idx,
                            section_hint=section_hint,
                            rows=matrix,
                        )
                    )

    auditor_bundle = AuditorReportSections(
        pages_found=auditor_pages,
        opinion_and_basis=opinion_blocks,
        key_audit_matters=kam_blocks,
        emphasis_of_matter=eom_blocks,
        caro_and_controls=caro_blocks,
        raw_auditor_pages=raw_auditor_pages,
    )

    return ExtractedReportBundle(
        source_file=pdf_path,
        total_pages=total_pages,
        statement_type_hint=_detect_statement_type("\n".join(sample_chunks)),
        section_pages=section_pages,
        auditor_report=auditor_bundle,
        tables=tables,
        forensic_note_excerpts=forensic_excerpts,
    )