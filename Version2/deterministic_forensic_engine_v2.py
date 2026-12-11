import json
from pathlib import Path
from typing import Dict, List, Optional, Union
from pydantic import BaseModel, Field


def _safe_div(num: Optional[float], den: Optional[float]) -> Optional[float]:
    if num is None or den is None or den == 0:
        return None
    return num / den


def _avg(curr: Optional[float], prev: Optional[float]) -> Optional[float]:
    if curr is None and prev is None:
        return None
    if curr is None:
        return prev
    if prev is None:
        return curr
    return (curr + prev) / 2.0


class FinancialYearData(BaseModel):
    fiscal_year: str
    revenue: float
    cogs: float = 0.0
    sga_expense: float = 0.0
    depreciation_amortization: float = 0.0
    operating_profit_ebit: float = 0.0
    interest_expense: float = 0.0
    profit_before_tax: float = 0.0
    tax_expense: float = 0.0
    net_income_pat: float = 0.0
    eps_growth_pct: Optional[float] = None

    cash_and_equivalents: float = 0.0
    short_term_investments: float = 0.0
    trade_receivables: float = 0.0
    inventory: float = 0.0
    other_current_assets: float = 0.0
    total_current_assets: float = 0.0

    net_ppe: float = 0.0
    goodwill_and_intangibles: float = 0.0
    total_assets: float = 0.0

    trade_payables: float = 0.0
    short_term_debt: float = 0.0
    total_current_liabilities: float = 0.0

    long_term_debt: float = 0.0
    lease_liabilities: float = 0.0
    shareholders_equity: float = 0.0
    minority_interest: float = 0.0
    shares_outstanding: Optional[float] = None

    cfo: float = 0.0
    cfi: float = 0.0
    capex: float = 0.0
    cash_taxes_paid: Optional[float] = None
    principal_repayments: float = 0.0


class MarketValuationInputs(BaseModel):
    market_cap: Optional[float] = None


class YearlyRatios(BaseModel):
    fiscal_year: str
    gross_margin: Optional[float] = None
    ebitda_margin: Optional[float] = None
    operating_margin: Optional[float] = None
    net_profit_margin: Optional[float] = None
    roce: Optional[float] = None
    roic: Optional[float] = None
    roe: Optional[float] = None
    dupont_net_margin: Optional[float] = None
    dupont_asset_turnover: Optional[float] = None
    dupont_equity_multiplier: Optional[float] = None
    roa: Optional[float] = None
    current_ratio: Optional[float] = None
    quick_ratio: Optional[float] = None
    cash_ratio: Optional[float] = None
    debt_to_equity: Optional[float] = None
    net_debt_to_ebitda: Optional[float] = None
    interest_coverage: Optional[float] = None
    dscr: Optional[float] = None
    inventory_turnover: Optional[float] = None
    dio: Optional[float] = None
    receivables_turnover: Optional[float] = None
    dso: Optional[float] = None
    payables_turnover: Optional[float] = None
    dpo: Optional[float] = None
    cash_conversion_cycle: Optional[float] = None
    fixed_asset_turnover: Optional[float] = None
    pe_ratio: Optional[float] = None
    peg_ratio: Optional[float] = None
    ev_to_ebitda: Optional[float] = None
    pb_ratio: Optional[float] = None
    price_to_fcf: Optional[float] = None
    fcf_yield: Optional[float] = None
    fcf: Optional[float] = None
    sloan_accruals_ratio: Optional[float] = None
    capex_to_depreciation: Optional[float] = None


class BeneishMScoreResult(BaseModel):
    fiscal_year: str
    dsri: Optional[float] = None
    gmi: Optional[float] = None
    aqi: Optional[float] = None
    sgi: Optional[float] = None
    depi: Optional[float] = None
    sgai: Optional[float] = None
    lvgi: Optional[float] = None
    tata: Optional[float] = None
    m_score: Optional[float] = None
    risk_zone: str = "INSUFFICIENT_DATA"


class PiotroskiFScoreResult(BaseModel):
    fiscal_year: str
    total_score: int = 0
    criteria_met: Dict[str, bool] = Field(default_factory=dict)
    health_band: str = "INSUFFICIENT_DATA"


class DeterministicAnalysisOutput(BaseModel):
    company_name: str
    yearly_ratios: List[YearlyRatios]
    cumulative_cfo_to_pat: Optional[float] = None
    earnings_quality_flag: Optional[str] = None
    beneish_m_score: Optional[BeneishMScoreResult] = None
    piotroski_f_score: Optional[PiotroskiFScoreResult] = None


def sort_and_deduplicate_years(years: List[FinancialYearData]) -> List[FinancialYearData]:
    # Later records for the same fiscal_year overwrite earlier ones; sorted chronologically
    deduped: Dict[str, FinancialYearData] = {}
    for yr in years:
        deduped[yr.fiscal_year.strip()] = yr
    return [deduped[k] for k in sorted(deduped.keys())]


def load_years_from_json(json_path: Union[str, Path]) -> List[FinancialYearData]:
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    items = data["years"] if isinstance(data, dict) and "years" in data else data
    parsed = [FinancialYearData.model_validate(row) for row in items]
    return sort_and_deduplicate_years(parsed)


def save_years_to_json(years: List[FinancialYearData], json_path: Union[str, Path]) -> Path:
    ordered = sort_and_deduplicate_years(years)
    target = Path(json_path)
    target.write_text(
        json.dumps([y.model_dump() for y in ordered], indent=2),
        encoding="utf-8",
    )
    return target


def compute_yearly_ratios(
    curr: FinancialYearData,
    prev: Optional[FinancialYearData] = None,
    market: Optional[MarketValuationInputs] = None,
    is_latest: bool = False,
) -> YearlyRatios:
    ebitda = curr.operating_profit_ebit + curr.depreciation_amortization
    total_debt = curr.short_term_debt + curr.long_term_debt + curr.lease_liabilities
    total_cash = curr.cash_and_equivalents + curr.short_term_investments
    net_debt = total_debt - total_cash

    gross_margin = _safe_div(curr.revenue - curr.cogs, curr.revenue)
    ebitda_margin = _safe_div(ebitda, curr.revenue)
    operating_margin = _safe_div(curr.operating_profit_ebit, curr.revenue)
    net_profit_margin = _safe_div(curr.net_income_pat, curr.revenue)

    capital_employed = curr.total_assets - curr.total_current_liabilities
    roce = _safe_div(curr.operating_profit_ebit, capital_employed)

    eff_tax = _safe_div(curr.tax_expense, curr.profit_before_tax)
    eff_tax = max(0.0, min(eff_tax, 1.0)) if eff_tax is not None else 0.25
    nopat = curr.operating_profit_ebit * (1.0 - eff_tax)
    invested_capital = total_debt + curr.shareholders_equity - total_cash
    roic = _safe_div(nopat, invested_capital)

    avg_equity = _avg(curr.shareholders_equity, prev.shareholders_equity if prev else None)
    avg_assets = _avg(curr.total_assets, prev.total_assets if prev else None)
    roe = _safe_div(curr.net_income_pat, avg_equity)
    roa = _safe_div(curr.net_income_pat, avg_assets)

    asset_turnover = _safe_div(curr.revenue, avg_assets)
    equity_multiplier = _safe_div(avg_assets, avg_equity)

    current_ratio = _safe_div(curr.total_current_assets, curr.total_current_liabilities)
    quick_ratio = _safe_div(total_cash + curr.trade_receivables, curr.total_current_liabilities)
    cash_ratio = _safe_div(total_cash, curr.total_current_liabilities)

    debt_to_equity = _safe_div(total_debt, curr.shareholders_equity)
    net_debt_to_ebitda = _safe_div(net_debt, ebitda)
    interest_coverage = _safe_div(curr.operating_profit_ebit, curr.interest_expense)
    cash_taxes = curr.cash_taxes_paid if curr.cash_taxes_paid is not None else curr.tax_expense
    dscr = _safe_div(ebitda - cash_taxes, curr.principal_repayments + curr.interest_expense)

    avg_inv = _avg(curr.inventory, prev.inventory if prev else None)
    avg_rec = _avg(curr.trade_receivables, prev.trade_receivables if prev else None)
    avg_pay = _avg(curr.trade_payables, prev.trade_payables if prev else None)
    avg_ppe = _avg(curr.net_ppe, prev.net_ppe if prev else None)

    inv_turn = _safe_div(curr.cogs, avg_inv)
    dio = _safe_div(365.0, inv_turn)
    rec_turn = _safe_div(curr.revenue, avg_rec)
    dso = _safe_div(365.0, rec_turn)
    pay_turn = _safe_div(curr.cogs, avg_pay)
    dpo = _safe_div(365.0, pay_turn)
    ccc = (dio + dso - dpo) if (dio is not None and dso is not None and dpo is not None) else None
    fixed_asset_turn = _safe_div(curr.revenue, avg_ppe)

    fcf = curr.cfo - curr.capex
    sloan_accruals = _safe_div(curr.net_income_pat - curr.cfo - curr.cfi, avg_assets)
    capex_to_dep = _safe_div(curr.capex, curr.depreciation_amortization)

    pe = peg = ev_ebitda = pb = p_fcf = fcf_yield = None
    if is_latest and market and market.market_cap:
        mc = market.market_cap
        ev = mc + total_debt + curr.minority_interest - total_cash
        pe = _safe_div(mc, curr.net_income_pat)
        if pe is not None and curr.eps_growth_pct and curr.eps_growth_pct > 0:
            peg = _safe_div(pe, curr.eps_growth_pct)
        ev_ebitda = _safe_div(ev, ebitda)
        pb = _safe_div(mc, curr.shareholders_equity)
        p_fcf = _safe_div(mc, fcf)
        fcf_yield = _safe_div(fcf, ev)

    return YearlyRatios(
        fiscal_year=curr.fiscal_year,
        gross_margin=gross_margin,
        ebitda_margin=ebitda_margin,
        operating_margin=operating_margin,
        net_profit_margin=net_profit_margin,
        roce=roce,
        roic=roic,
        roe=roe,
        dupont_net_margin=net_profit_margin,
        dupont_asset_turnover=asset_turnover,
        dupont_equity_multiplier=equity_multiplier,
        roa=roa,
        current_ratio=current_ratio,
        quick_ratio=quick_ratio,
        cash_ratio=cash_ratio,
        debt_to_equity=debt_to_equity,
        net_debt_to_ebitda=net_debt_to_ebitda,
        interest_coverage=interest_coverage,
        dscr=dscr,
        inventory_turnover=inv_turn,
        dio=dio,
        receivables_turnover=rec_turn,
        dso=dso,
        payables_turnover=pay_turn,
        dpo=dpo,
        cash_conversion_cycle=ccc,
        fixed_asset_turnover=fixed_asset_turn,
        pe_ratio=pe,
        peg_ratio=peg,
        ev_to_ebitda=ev_ebitda,
        pb_ratio=pb,
        price_to_fcf=p_fcf,
        fcf_yield=fcf_yield,
        fcf=fcf,
        sloan_accruals_ratio=sloan_accruals,
        capex_to_depreciation=capex_to_dep,
    )


def compute_beneish_m_score(curr: FinancialYearData, prev: FinancialYearData) -> BeneishMScoreResult:
    dsri = _safe_div(_safe_div(curr.trade_receivables, curr.revenue), _safe_div(prev.trade_receivables, prev.revenue))

    gm_curr = _safe_div(curr.revenue - curr.cogs, curr.revenue)
    gm_prev = _safe_div(prev.revenue - prev.cogs, prev.revenue)
    gmi = _safe_div(gm_prev, gm_curr)

    aq_curr = 1.0 - _safe_div(curr.total_current_assets + curr.net_ppe + curr.short_term_investments, curr.total_assets)
    aq_prev = 1.0 - _safe_div(prev.total_current_assets + prev.net_ppe + prev.short_term_investments, prev.total_assets)
    aqi = _safe_div(aq_curr, aq_prev)

    sgi = _safe_div(curr.revenue, prev.revenue)

    dep_rate_curr = _safe_div(curr.depreciation_amortization, curr.depreciation_amortization + curr.net_ppe)
    dep_rate_prev = _safe_div(prev.depreciation_amortization, prev.depreciation_amortization + prev.net_ppe)
    depi = _safe_div(dep_rate_prev, dep_rate_curr)

    sgai = _safe_div(_safe_div(curr.sga_expense, curr.revenue), _safe_div(prev.sga_expense, prev.revenue))

    debt_curr = curr.short_term_debt + curr.long_term_debt + curr.lease_liabilities
    debt_prev = prev.short_term_debt + prev.long_term_debt + prev.lease_liabilities
    lvgi = _safe_div(_safe_div(debt_curr, curr.total_assets), _safe_div(debt_prev, prev.total_assets))

    tata = _safe_div(curr.net_income_pat - curr.cfo, curr.total_assets)

    components = [dsri, gmi, aqi, sgi, depi, sgai, lvgi, tata]
    if any(c is None for c in components):
        return BeneishMScoreResult(
            fiscal_year=curr.fiscal_year, dsri=dsri, gmi=gmi, aqi=aqi, sgi=sgi,
            depi=depi, sgai=sgai, lvgi=lvgi, tata=tata, m_score=None, risk_zone="INSUFFICIENT_DATA"
        )

    m_score = (
        -4.84
        + 0.920 * dsri
        + 0.528 * gmi
        + 0.404 * aqi
        + 0.892 * sgi
        + 0.115 * depi
        - 0.172 * sgai
        + 4.679 * tata
        - 0.327 * lvgi
    )

    if m_score < -2.22:
        zone = "LOW_PROBABILITY"
    elif m_score <= -1.78:
        zone = "GREY_ZONE"
    else:
        zone = "HIGH_PROBABILITY_MANIPULATION"

    return BeneishMScoreResult(
        fiscal_year=curr.fiscal_year, dsri=dsri, gmi=gmi, aqi=aqi, sgi=sgi,
        depi=depi, sgai=sgai, lvgi=lvgi, tata=tata, m_score=m_score, risk_zone=zone
    )


def compute_piotroski_f_score(curr: FinancialYearData, prev: FinancialYearData) -> PiotroskiFScoreResult:
    roa_curr = _safe_div(curr.net_income_pat, curr.total_assets) or 0.0
    roa_prev = _safe_div(prev.net_income_pat, prev.total_assets) or 0.0

    ltd_ratio_curr = _safe_div(curr.long_term_debt, curr.total_assets) or 0.0
    ltd_ratio_prev = _safe_div(prev.long_term_debt, prev.total_assets) or 0.0

    cr_curr = _safe_div(curr.total_current_assets, curr.total_current_liabilities) or 0.0
    cr_prev = _safe_div(prev.total_current_assets, prev.total_current_liabilities) or 0.0

    gm_curr = _safe_div(curr.revenue - curr.cogs, curr.revenue) or 0.0
    gm_prev = _safe_div(prev.revenue - prev.cogs, prev.revenue) or 0.0

    at_curr = _safe_div(curr.revenue, curr.total_assets) or 0.0
    at_prev = _safe_div(prev.revenue, prev.total_assets) or 0.0

    no_dilution = True
    if curr.shares_outstanding is not None and prev.shares_outstanding is not None:
        no_dilution = curr.shares_outstanding <= prev.shares_outstanding

    criteria = {
        "1_positive_roa": roa_curr > 0,
        "2_positive_cfo": curr.cfo > 0,
        "3_improving_roa": roa_curr > roa_prev,
        "4_cfo_gt_net_income": curr.cfo > curr.net_income_pat,
        "5_lower_lt_debt_ratio": ltd_ratio_curr < ltd_ratio_prev,
        "6_improving_current_ratio": cr_curr > cr_prev,
        "7_no_equity_dilution": no_dilution,
        "8_improving_gross_margin": gm_curr > gm_prev,
        "9_improving_asset_turnover": at_curr > at_prev,
    }

    score = sum(1 for v in criteria.values() if v)
    if score >= 8:
        band = "STRONG_FUNDAMENTAL_HEALTH"
    elif score >= 4:
        band = "MODERATE_MIXED"
    else:
        band = "SEVERE_DETERIORATION"

    return PiotroskiFScoreResult(
        fiscal_year=curr.fiscal_year,
        total_score=score,
        criteria_met=criteria,
        health_band=band,
    )


def run_deterministic_analysis(
    company_name: str,
    years: List[FinancialYearData],
    market: Optional[MarketValuationInputs] = None,
) -> DeterministicAnalysisOutput:
    ordered_years = sort_and_deduplicate_years(years)
    yearly_ratios: List[YearlyRatios] = []
    for idx, yr in enumerate(ordered_years):
        prev_yr = ordered_years[idx - 1] if idx > 0 else None
        is_latest = idx == len(ordered_years) - 1
        yearly_ratios.append(compute_yearly_ratios(yr, prev_yr, market, is_latest=is_latest))

    window = ordered_years[-5:] if len(ordered_years) >= 5 else ordered_years
    sum_cfo = sum(y.cfo for y in window)
    sum_pat = sum(y.net_income_pat for y in window)
    cum_cfo_pat = _safe_div(sum_cfo, sum_pat)

    eq_flag = None
    if cum_cfo_pat is not None:
        if cum_cfo_pat < 0.70:
            eq_flag = "CRITICAL_EARNINGS_QUALITY_FLAG (<0.70)"
        elif cum_cfo_pat < 0.80:
            eq_flag = "WARNING_LOW_CASH_CONVERSION"
        else:
            eq_flag = "HEALTHY_CASH_CONVERSION"

    beneish = compute_beneish_m_score(ordered_years[-1], ordered_years[-2]) if len(ordered_years) >= 2 else None
    piotroski = compute_piotroski_f_score(ordered_years[-1], ordered_years[-2]) if len(ordered_years) >= 2 else None

    return DeterministicAnalysisOutput(
        company_name=company_name,
        yearly_ratios=yearly_ratios,
        cumulative_cfo_to_pat=cum_cfo_pat,
        earnings_quality_flag=eq_flag,
        beneish_m_score=beneish,
        piotroski_f_score=piotroski,
    )