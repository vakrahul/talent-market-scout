"""Multi-currency, multi-period salary parser and normalizer.

Handles messy real-world pay data:
  - Hourly, daily, monthly, annual, and Indian LPA (Lakhs Per Annum) formats
  - Structured API pay fields vs. free-text salary snippets in job descriptions
  - Distinguishes true employer-disclosed pay from Adzuna predicted estimates
  - Converts all compensation into a single target currency and period (annual or hourly)
  - Filters implausible spam/placeholder values cleanly
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

# Transparent reference FX rates (value of 1 unit of currency in USD).
# Documented in Run Notes whenever cross-currency conversion is applied.
USD_PER_UNIT: dict[str, float] = {
    "USD": 1.0,
    "EUR": 1.08,
    "GBP": 1.27,
    "CAD": 0.73,
    "AUD": 0.65,
    "SGD": 0.74,
    "CHF": 1.13,
    "NZD": 0.60,
    "INR": 0.0118,  # ~84.7 INR per USD
    "PLN": 0.25,
    "BRL": 0.18,
    "MXN": 0.052,
    "ZAR": 0.055,
}

CURRENCY_SYMBOLS: dict[str, str] = {
    "USD": "$",
    "INR": "₹",
    "GBP": "£",
    "EUR": "€",
    "CAD": "C$",
    "AUD": "A$",
    "SGD": "S$",
    "CHF": "CHF ",
}

HOURS_PER_YEAR = 2080.0
DAYS_PER_YEAR = 260.0
MONTHS_PER_YEAR = 12.0

# Regex for Indian LPA / Lakhs expressions: e.g., "8 - 12 LPA", "10.5 LPA", "₹8-15 Lakhs"
_LPA_RE = re.compile(
    r"(?:₹|rs\.?|inr)?\s*(\d+(?:\.\d+)?)\s*(?:[-–—to]+\s*(?:₹|rs\.?|inr)?\s*(\d+(?:\.\d+)?))?\s*(?:lpa|lakhs?\s*(?:per\s*annum|p\.?a\.?|/\s*yr)?)\b",
    re.IGNORECASE,
)

# Regex for currency-prefixed numbers/ranges: e.g., "$120,000 - $150,000", "$65/hr", "£55k - £70k"
_CURRENCY_RANGE_RE = re.compile(
    r"(?P<sym>\$|£|€|₹|USD|INR|GBP|EUR|CAD|AUD|SGD|RS\.?)\s*"
    r"(?P<min>\d[\d,]*(?:\.\d+)?)\s*(?P<min_k>[kK])?\s*"
    r"(?:(?:[-–—]|to)\s*(?:\$|£|€|₹|USD|INR|GBP|EUR|CAD|AUD|SGD|RS\.?)?\s*"
    r"(?P<max>\d[\d,]*(?:\.\d+)?)\s*(?P<max_k>[kK])?)?\s*"
    r"(?P<period>(?:/|\s*per\s*|\s*p\.?\s*)?(?:hr|hour|hourly|day|daily|mo|month|monthly|yr|year|yearly|annum|annual|pa|p\.a\.))?",
    re.IGNORECASE,
)

_SYM_TO_CODE = {
    "$": "USD",
    "USD": "USD",
    "£": "GBP",
    "GBP": "GBP",
    "€": "EUR",
    "EUR": "EUR",
    "₹": "INR",
    "INR": "INR",
    "RS": "INR",
    "RS.": "INR",
    "CAD": "CAD",
    "AUD": "AUD",
    "SGD": "SGD",
}


@dataclass
class NormalizedSalary:
    """Normalized compensation data point in target currency and period."""

    min_val: float
    max_val: float
    midpoint: float
    currency: str
    period: str  # "annual" | "hourly"
    is_disclosed: bool
    source_currency: str
    source_period: str
    fx_converted: bool = False
    period_converted: bool = False
    extraction_source: str = "api"  # "api" | "text" | "predicted"


def convert_currency(amount: float, from_currency: str, to_currency: str) -> tuple[float, bool]:
    src = (from_currency or "USD").upper()
    dst = (to_currency or "USD").upper()
    if src == dst:
        return amount, False
    src_rate = USD_PER_UNIT.get(src, 1.0)
    dst_rate = USD_PER_UNIT.get(dst, 1.0)
    usd_val = amount * src_rate
    return usd_val / dst_rate, True


def _to_annual(amount: float, period: str) -> tuple[float, bool]:
    p = (period or "annual").lower()
    if p == "hourly":
        return amount * HOURS_PER_YEAR, True
    if p == "daily":
        return amount * DAYS_PER_YEAR, True
    if p == "monthly":
        return amount * MONTHS_PER_YEAR, True
    return amount, False


def _from_annual(amount: float, target_period: str) -> tuple[float, bool]:
    if (target_period or "annual").lower() == "hourly":
        return amount / HOURS_PER_YEAR, True
    return amount, False


def _infer_period_from_magnitude(midpoint: float, currency: str, explicit_period: str | None) -> str:
    if explicit_period:
        ep = explicit_period.lower()
        if any(k in ep for k in ("hr", "hour")):
            return "hourly"
        if "day" in ep or "daily" in ep:
            return "daily"
        if "mo" in ep:
            return "monthly"
        if any(k in ep for k in ("yr", "year", "annum", "annual", "pa", "p.a")):
            return "annual"

    usd_eq, _ = convert_currency(midpoint, currency, "USD")
    # Heuristic guard when API or snippet omits pay period
    if 7.0 <= usd_eq <= 250.0:
        return "hourly"
    if 250.0 < usd_eq <= 1400.0:
        return "daily"
    if 1400.0 < usd_eq <= 2400.0 and currency != "INR":
        return "monthly"
    return "annual"


def _is_plausible_annual_usd(annual_amount: float, currency: str) -> bool:
    usd_eq, _ = convert_currency(annual_amount, currency, "USD")
    # Floor $2,400 USD (~₹2 LPA in India) to avoid filtering legit entry-level India roles;
    # Ceiling $1.5M USD to reject placeholder/corrupted listings.
    return 2400.0 <= usd_eq <= 1_500_000.0


def parse_salary_from_text(
    text: str | None,
    default_currency: str = "USD",
) -> tuple[float, float, str, str] | None:
    """Extract `(min_val, max_val, currency, period)` from free-text salary mentions."""
    if not text:
        return None

    # 1. Indian LPA / Lakhs pattern first (high precision for India markets)
    lpa_match = _LPA_RE.search(text)
    if lpa_match:
        lo = float(lpa_match.group(1)) * 100_000.0
        hi = float(lpa_match.group(2)) * 100_000.0 if lpa_match.group(2) else lo
        if lo > hi:
            lo, hi = hi, lo
        if _is_plausible_annual_usd((lo + hi) / 2.0, "INR"):
            return lo, hi, "INR", "annual"

    # 2. General currency-prefixed range/value pattern
    for match in _CURRENCY_RANGE_RE.finditer(text):
        sym_raw = (match.group("sym") or "").upper()
        currency = _SYM_TO_CODE.get(sym_raw, default_currency.upper())
        # Disambiguate "$" when posting is from CA/AU/SG
        if sym_raw == "$" and default_currency.upper() in ("CAD", "AUD", "SGD"):
            currency = default_currency.upper()

        lo_str = (match.group("min") or "").replace(",", "")
        hi_str = (match.group("max") or "").replace(",", "")
        if not lo_str:
            continue
        lo = float(lo_str)
        hi = float(hi_str) if hi_str else lo

        min_k = bool(match.group("min_k"))
        max_k = bool(match.group("max_k"))
        if min_k:
            lo *= 1000.0
        if max_k:
            hi *= 1000.0
        # Handle "$120 - 150k" where only the upper bound carries the 'k' suffix
        if max_k and not min_k and lo < 1000.0:
            lo *= 1000.0
        if lo > hi:
            lo, hi = hi, lo

        mid = (lo + hi) / 2.0
        period = _infer_period_from_magnitude(mid, currency, match.group("period"))
        annual_mid, _ = _to_annual(mid, period)
        if _is_plausible_annual_usd(annual_mid, currency):
            return lo, hi, currency, period

    return None


def normalize_posting_salary(
    posting: dict[str, Any],
    target_currency: str = "USD",
    target_period: str = "annual",
    llm_extracted_salary_text: str | None = None,
) -> NormalizedSalary | None:
    """Normalize compensation for a single posting into target currency and period.

    Precedence:
      1. Employer-disclosed structured API salary (`salary_is_predicted == False`)
      2. Explicit salary text extracted from `raw_salary_text`, `llm_extracted_salary_text`,
         or the job description
      3. API-predicted salary (`salary_is_predicted == True`) — flagged `is_disclosed=False`
         so it is NEVER counted in employer disclosure rate!
    """
    target_currency = (target_currency or "USD").upper()
    target_period = "hourly" if (target_period or "annual").lower() == "hourly" else "annual"
    default_cc_currency = (posting.get("salary_currency") or "").upper() or {
        "in": "INR",
        "gb": "GBP",
        "uk": "GBP",
        "ca": "CAD",
        "au": "AUD",
        "de": "EUR",
        "fr": "EUR",
        "nl": "EUR",
        "sg": "SGD",
    }.get(str(posting.get("country_code") or "us").lower(), "USD")

    sal_min = posting.get("salary_min")
    sal_max = posting.get("salary_max")
    is_predicted = bool(posting.get("salary_is_predicted"))

    def _build(
        lo: float,
        hi: float,
        src_curr: str,
        src_period: str,
        disclosed: bool,
        src_tag: str,
    ) -> NormalizedSalary | None:
        if lo <= 0 and hi <= 0:
            return None
        lo = lo if lo > 0 else hi
        hi = hi if hi > 0 else lo
        if lo > hi:
            lo, hi = hi, lo
        mid = (lo + hi) / 2.0
        inferred_period = _infer_period_from_magnitude(mid, src_curr, src_period)

        ann_lo, p_conv1 = _to_annual(lo, inferred_period)
        ann_hi, _ = _to_annual(hi, inferred_period)
        ann_mid = (ann_lo + ann_hi) / 2.0
        if not _is_plausible_annual_usd(ann_mid, src_curr):
            return None

        tgt_ann_lo, fx_conv = convert_currency(ann_lo, src_curr, target_currency)
        tgt_ann_hi, _ = convert_currency(ann_hi, src_curr, target_currency)

        final_lo, p_conv2 = _from_annual(tgt_ann_lo, target_period)
        final_hi, _ = _from_annual(tgt_ann_hi, target_period)
        final_mid = (final_lo + final_hi) / 2.0

        return NormalizedSalary(
            min_val=round(final_lo, 2),
            max_val=round(final_hi, 2),
            midpoint=round(final_mid, 2),
            currency=target_currency,
            period=target_period,
            is_disclosed=disclosed,
            source_currency=src_curr,
            source_period=inferred_period,
            fx_converted=fx_conv,
            period_converted=(inferred_period != target_period) or p_conv1 or p_conv2,
            extraction_source=src_tag,
        )

    # 1. Structured employer-disclosed API fields
    if (sal_min is not None or sal_max is not None) and not is_predicted:
        lo = float(sal_min if sal_min is not None else sal_max)
        hi = float(sal_max if sal_max is not None else sal_min)
        built = _build(
            lo,
            hi,
            default_cc_currency,
            str(posting.get("salary_period") or ""),
            disclosed=True,
            src_tag="api",
        )
        if built:
            return built

    # 2. Free-text salary parsing (raw_salary_text, LLM-extracted snippet, or description)
    for candidate_text in (
        posting.get("raw_salary_text"),
        llm_extracted_salary_text,
        posting.get("description"),
    ):
        parsed = parse_salary_from_text(candidate_text, default_currency=default_cc_currency)
        if parsed:
            lo, hi, cur, per = parsed
            built = _build(lo, hi, cur, per, disclosed=True, src_tag="text")
            if built:
                return built

    # 3. API-predicted salary (strictly flagged is_disclosed=False)
    if (sal_min is not None or sal_max is not None) and is_predicted:
        lo = float(sal_min if sal_min is not None else sal_max)
        hi = float(sal_max if sal_max is not None else sal_min)
        built = _build(
            lo,
            hi,
            default_cc_currency,
            str(posting.get("salary_period") or ""),
            disclosed=False,
            src_tag="predicted",
        )
        if built:
            return built

    return None


def format_money(amount: float | None, currency: str = "USD", period: str = "annual") -> str:
    """Format a monetary figure cleanly for Markdown briefs and UI cards."""
    if amount is None:
        return "N/A"
    cur = (currency or "USD").upper()
    sym = CURRENCY_SYMBOLS.get(cur, f"{cur} ")
    suffix = "/hr" if period == "hourly" else "/yr"
    if period == "hourly":
        return f"{sym}{amount:,.2f}{suffix}"
    if cur == "INR" and amount >= 100_000:
        lakhs = amount / 100_000.0
        return f"{sym}{amount:,.0f}{suffix} ({lakhs:.1f} LPA)"
    return f"{sym}{amount:,.0f}{suffix}"
