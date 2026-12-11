import json
import re
from typing import Callable, List, Literal, Optional
from pydantic import BaseModel, Field

from universal_pdf_extractor import ExtractedReportBundle
from deterministic_forensic_engine import DeterministicAnalysisOutput


SeverityLevel = Literal["INFO", "WARNING", "HIGH_RISK", "CRITICAL"]


class ForensicFlag(BaseModel):
    check_id: str
    category: str
    severity: SeverityLevel
    quantitative_evidence: str
    footnote_reference: str
    financial_impact_estimate: str


class ForensicReportOutput(BaseModel):
    company_name: str
    auditor_opinion_summary: str
    between_the_lines_observations: List[str] = Field(default_factory=list)
    flags: List[ForensicFlag] = Field(default_factory=list)


FORENSIC_SYSTEM_INSTRUCTIONS = """You are an institutional-grade forensic accountant and financial auditor.
Analyze the provided deterministic financial ratios, cash-flow quality metrics, Beneish M-Score, Piotroski F-Score,
Independent Auditor's Report excerpts (Opinion, KAMs, EOM, CARO), and footnote excerpts.

Evaluate these 11 forensic dimensions:
1. Inventory Valuation & COGS Manipulation (method switching, overhead absorption, obsolescence avoidance)
2. Capitalizing Current Operating Expenses (OpEx to CapEx / CWIP / Intangibles under development)
3. Depreciation & Useful Life Tweaks (SLM vs WDV switches, useful life extensions)
4. Revenue Recognition (Job work gross-up vs net conversion fee, channel stuffing, bill-and-hold)
5. Off-Balance-Sheet & Contingent Liabilities (tax demands, corporate guarantees vs tangible net worth)
6. Related Party Transactions (RPTs, circular sales, promoter loans/advances, royalties)
7. Cash & Yield Verification (phantom cash, low implied interest yield, earmarked/restricted cash)
8. Cookie Jar Reserves & Big Bath Accounting (provision write-backs, recurring exceptional items)
9. Tax & Regulatory Reconciliation (ETR anomalies vs statutory rate, DTA bloat)
10. M&A, Goodwill & Standalone vs Consolidated Divergence
11. Auditor Behavior, Governance & Equity Alignment (KAMs, CARO, audit trail/edit log, resignations, pledging)

Return ONLY valid JSON matching this exact schema:
{
  "company_name": "<string>",
  "auditor_opinion_summary": "<string>",
  "between_the_lines_observations": ["<string>", ...],
  "flags": [
    {
      "check_id": "<UPPER_SNAKE_CASE>",
      "category": "<string>",
      "severity": "INFO | WARNING | HIGH_RISK | CRITICAL",
      "quantitative_evidence": "<exact numbers/ratios/deltas>",
      "footnote_reference": "<Note number or Auditor page/section>",
      "financial_impact_estimate": "<estimated EBITDA/PAT/Debt impact or 'Not quantifiable from excerpts'>"
    }
  ]
}
"""


def build_forensic_prompt(
    bundle: ExtractedReportBundle,
    det_output: DeterministicAnalysisOutput,
    max_excerpts_per_category: int = 2,
) -> str:
    latest_ratios = det_output.yearly_ratios[-1].model_dump() if det_output.yearly_ratios else {}
    quant_summary = {
        "company_name": det_output.company_name,
        "years_analyzed": [r.fiscal_year for r in det_output.yearly_ratios],
        "cumulative_cfo_to_pat": det_output.cumulative_cfo_to_pat,
        "earnings_quality_flag": det_output.earnings_quality_flag,
        "beneish_m_score": det_output.beneish_m_score.model_dump() if det_output.beneish_m_score else None,
        "piotroski_f_score": det_output.piotroski_f_score.model_dump() if det_output.piotroski_f_score else None,
        "latest_year_ratios": latest_ratios,
    }

    auditor_payload = {
        "pages_found": bundle.auditor_report.pages_found,
        "opinion_and_basis": bundle.auditor_report.opinion_and_basis[:3],
        "key_audit_matters": bundle.auditor_report.key_audit_matters[:4],
        "emphasis_of_matter": bundle.auditor_report.emphasis_of_matter[:3],
        "caro_and_controls": bundle.auditor_report.caro_and_controls[:4],
    }

    trimmed_notes = {
        k: v[:max_excerpts_per_category]
        for k, v in bundle.forensic_note_excerpts.items()
        if v
    }

    return (
        f"{FORENSIC_SYSTEM_INSTRUCTIONS}\n\n"
        f"### 1. DETERMINISTIC QUANTITATIVE & SCORING SUMMARY\n"
        f"{json.dumps(quant_summary, indent=2)}\n\n"
        f"### 2. INDEPENDENT AUDITOR'S REPORT & CARO EXCERPTS\n"
        f"{json.dumps(auditor_payload, indent=2)}\n\n"
        f"### 3. TARGETED FORENSIC FOOTNOTE EXCERPTS\n"
        f"{json.dumps(trimmed_notes, indent=2)}\n\n"
        f"Respond with ONLY the JSON object."
    )


def _extract_json_block(raw_text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE).strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        return fence_match.group(1)
    brace_match = re.search(r"(\{.*\})", cleaned, flags=re.DOTALL)
    if brace_match:
        return brace_match.group(1)
    return cleaned


def make_hf_llm_callable(
    model_id: str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    use_4bit: bool = True,
    max_new_tokens: int = 1200,
) -> Callable[[str], str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, pipeline

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model_kwargs = {"device_map": "auto"}

    if use_4bit and torch.cuda.is_available():
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
    elif torch.cuda.is_available():
        model_kwargs["dtype"] = torch.float16
    else:
        model_kwargs["dtype"] = torch.float32

    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    gen_pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        return_full_text=False,
    )

    def _call(prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        formatted = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        outputs = gen_pipe(formatted)
        return outputs[0]["generated_text"]

    return _call


def run_forensic_llm_analysis(
    bundle: ExtractedReportBundle,
    det_output: DeterministicAnalysisOutput,
    llm_callable: Callable[[str], str],
    max_excerpts_per_category: int = 2,
) -> ForensicReportOutput:
    prompt = build_forensic_prompt(bundle, det_output, max_excerpts_per_category=max_excerpts_per_category)
    raw_response = llm_callable(prompt)
    json_str = _extract_json_block(raw_response)
    parsed = json.loads(json_str)
    return ForensicReportOutput.model_validate(parsed)