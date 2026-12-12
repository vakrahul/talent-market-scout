"""Deterministic, LLM-free fallbacks for every reasoning node.

The LLMRouter already fails over Gemini primary -> Gemini secondary -> Claude. These
fallbacks are the last line of defence: if *every* model is unavailable (quota, outage,
invalid keys), each node still produces a valid, schema-checked output so the graph
never crashes. Every use is logged in `llm_fallbacks` and in the context chain.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

from langchain_core.messages import AIMessage

from scout.analytics.salary import format_money
from scout.models.schemas import (
    BroadenedSearchPlan,
    ClarificationResolution,
    ClarifyingQuestion,
    ClarityAssessment,
    ComputedMarketMetrics,
    HiringOutlook,
    HiringRequest,
    MarketBriefLLM,
    MarketInsight,
    MarketRecommendations,
    MemoryContext,
    SearchPlan,
)
from scout.tools.jobs_api import ADZUNA_SUPPORTED_COUNTRIES, COUNTRY_CURRENCY_MAP

AMBIGUOUS_ROLE_TERMS = {
    "engineer", "analyst", "manager", "developer", "consultant", "specialist", "associate",
    "designer", "architect", "scientist", "technician", "administrator", "officer",
    "executive", "lead", "coordinator", "representative", "assistant",
}

ROLE_OPTIONS: dict[str, list[str]] = {
    "engineer": ["Software Engineer", "Civil Engineer", "Mechanical Engineer", "Electrical Engineer"],
    "analyst": ["Data Analyst", "Business Analyst", "Financial Analyst"],
    "developer": ["Backend Developer", "Frontend Developer", "Full Stack Developer"],
    "manager": ["Product Manager", "Project Manager", "Engineering Manager"],
    "scientist": ["Data Scientist", "Research Scientist"],
    "designer": ["Product Designer", "UX Designer", "Graphic Designer"],
    "consultant": ["Management Consultant", "IT Consultant", "Financial Consultant"],
}

US_STATES: dict[str, str] = {
    "alabama": "AL", "alaska": "AK", "arizona": "AZ", "arkansas": "AR", "california": "CA",
    "colorado": "CO", "connecticut": "CT", "delaware": "DE", "florida": "FL", "georgia": "GA",
    "hawaii": "HI", "idaho": "ID", "illinois": "IL", "indiana": "IN", "iowa": "IA",
    "kansas": "KS", "kentucky": "KY", "louisiana": "LA", "maine": "ME", "maryland": "MD",
    "massachusetts": "MA", "michigan": "MI", "minnesota": "MN", "mississippi": "MS",
    "missouri": "MO", "montana": "MT", "nebraska": "NE", "nevada": "NV",
    "new hampshire": "NH", "new jersey": "NJ", "new mexico": "NM", "new york": "NY",
    "north carolina": "NC", "north dakota": "ND", "ohio": "OH", "oklahoma": "OK",
    "oregon": "OR", "pennsylvania": "PA", "rhode island": "RI", "south carolina": "SC",
    "south dakota": "SD", "tennessee": "TN", "texas": "TX", "utah": "UT", "vermont": "VT",
    "virginia": "VA", "washington": "WA", "west virginia": "WV", "wisconsin": "WI",
    "wyoming": "WY",
}
US_STATE_ABBRS = set(US_STATES.values())

STATE_METROS: dict[str, list[str]] = {
    "texas": ["Austin, TX", "Dallas, TX", "Houston, TX"],
    "california": ["San Francisco, CA", "Los Angeles, CA", "San Diego, CA"],
    "new york": ["New York City, NY", "Buffalo, NY"],
    "washington": ["Seattle, WA", "Bellevue, WA"],
    "florida": ["Miami, FL", "Tampa, FL", "Orlando, FL"],
    "illinois": ["Chicago, IL"],
    "massachusetts": ["Boston, MA"],
    "georgia": ["Atlanta, GA"],
}

COUNTRY_WORDS: dict[str, str] = {
    "usa": "us", "us": "us", "united states": "us", "america": "us",
    "india": "in", "uk": "gb", "united kingdom": "gb", "england": "gb",
    "canada": "ca", "germany": "de", "australia": "au", "singapore": "sg",
    "france": "fr", "netherlands": "nl",
}

CITY_COUNTRY: dict[str, str] = {
    "bangalore": "in", "bengaluru": "in", "mumbai": "in", "hyderabad": "in", "pune": "in",
    "delhi": "in", "new delhi": "in", "chennai": "in", "gurgaon": "in", "gurugram": "in",
    "noida": "in", "kolkata": "in", "london": "gb", "manchester": "gb", "edinburgh": "gb",
    "toronto": "ca", "vancouver": "ca", "montreal": "ca", "sydney": "au", "melbourne": "au",
    "berlin": "de", "munich": "de", "singapore": "sg", "paris": "fr", "amsterdam": "nl",
}

COUNTRY_DISPLAY = {
    "us": "United States", "in": "India", "gb": "United Kingdom", "ca": "Canada",
    "au": "Australia", "de": "Germany", "sg": "Singapore", "fr": "France", "nl": "Netherlands",
}

TITLE_VARIANTS: dict[str, list[str]] = {
    "software engineer": ["Software Engineer", "Software Developer", "Backend Engineer"],
    "data analyst": ["Data Analyst", "Business Data Analyst", "BI Analyst"],
    "data scientist": ["Data Scientist", "Machine Learning Scientist"],
    "data engineer": ["Data Engineer", "Big Data Engineer", "ETL Developer"],
    "product manager": ["Product Manager", "Product Owner"],
    "business analyst": ["Business Analyst", "Business Systems Analyst"],
}

VAGUE_ANSWERS = {
    "", "idk", "i dont know", "i don't know", "dont know", "don't know", "not sure",
    "any", "anything", "whatever", "general", "no idea", "n/a", "na", "skip", "none",
    "up to you", "you decide", "doesn't matter", "doesnt matter", "idk whatever",
}

_SENIORITY_WORDS = {
    "intern": "intern", "junior": "junior", "jr": "junior", "entry": "junior",
    "mid": "mid", "senior": "senior", "sr": "senior", "staff": "staff",
    "lead": "lead", "principal": "staff",
}


def _infer_country(location: str) -> str:
    loc = (location or "").strip().lower()
    if not loc:
        return "us"
    for city, cc in CITY_COUNTRY.items():
        if city in loc:
            return cc
    for word, cc in COUNTRY_WORDS.items():
        if re.search(rf"\b{re.escape(word)}\b", loc):
            return cc
    if any(state in loc for state in US_STATES):
        return "us"
    tokens = re.findall(r"\b[A-Za-z]{2}\b", location or "")
    if any(t.upper() in US_STATE_ABBRS for t in tokens):
        return "us"
    return "us"


def _is_broad_location(location: str) -> bool:
    loc = (location or "").strip().lower().rstrip(".")
    if not loc:
        return True
    if loc in US_STATES or loc in COUNTRY_WORDS:
        return True
    return False


def _split_request(raw: str) -> tuple[str, str]:
    text = (raw or "").strip()
    for sep in (",", " in ", " - ", " @ "):
        if sep in text:
            role, loc = text.split(sep, 1)
            return role.strip(), loc.strip().strip(",")
    return text, ""


def _detect_currency(raw: str, country_code: str) -> str:
    low = raw.lower()
    for token, cur in (("inr", "INR"), ("lpa", "INR"), ("₹", "INR"), ("usd", "USD"), ("$", "USD"),
                       ("gbp", "GBP"), ("£", "GBP"), ("eur", "EUR"), ("€", "EUR"), ("cad", "CAD"),
                       ("aud", "AUD")):
        if token in low:
            return cur
    return COUNTRY_CURRENCY_MAP.get(country_code, "USD")


def heuristic_intake(raw_request: str, mem_ctx: MemoryContext) -> ClarityAssessment:
    """Rule-based clarity check used when every LLM is unavailable."""
    role_raw, location = _split_request(raw_request)
    # Strip currency / work-mode tokens from the location part
    location = re.sub(r"\b(usd|inr|gbp|eur|cad|aud|remote|hybrid|onsite|on-site)\b", "", location,
                      flags=re.IGNORECASE).strip(" ,")
    role = role_raw.strip() or "Unspecified Role"
    cc = _infer_country(location or raw_request)
    seniority = "any"
    for word, level in _SENIORITY_WORDS.items():
        if re.search(rf"\b{word}\b", role.lower()):
            seniority = level
            break
    work_mode = "any"
    for mode in ("remote", "hybrid", "onsite"):
        if mode in raw_request.lower():
            work_mode = mode

    req = HiringRequest(
        raw_query=raw_request,
        role=role,
        location=location or "Unspecified",
        country_code=cc,
        seniority=seniority,  # type: ignore[arg-type]
        work_mode=work_mode,  # type: ignore[arg-type]
        currency=_detect_currency(raw_request, cc),
    )

    questions: list[ClarifyingQuestion] = []
    role_key = role.lower().strip()
    if role_key in AMBIGUOUS_ROLE_TERMS:
        options = list(ROLE_OPTIONS.get(role_key, [f"{role} (Technology)", f"{role} (Operations)"]))
        remembered = mem_ctx.disambiguations.get(role_key)
        if remembered:
            options = [remembered.resolved_value] + [o for o in options if o != remembered.resolved_value]
        questions.append(
            ClarifyingQuestion(
                id="role_specialization",
                field="role",
                question=f"Which kind of {role} are you hiring for?",
                reason=f"'{role}' spans several job families with very different pay and skills.",
                suggested_options=options[:4],
                default_if_skipped=options[0],
            )
        )
    if _is_broad_location(location):
        loc_key = location.lower().strip()
        metros = STATE_METROS.get(loc_key, [])
        options = metros + ([f"Statewide {location}"] if loc_key in US_STATES else [])
        if not location:
            options = ["Remote", "New York City, NY", "Bangalore"]
        questions.append(
            ClarifyingQuestion(
                id="location_scope",
                field="location",
                question=(
                    f"Should we benchmark a specific city in {location} or the whole region?"
                    if location
                    else "Which city or region should we benchmark?"
                ),
                reason="Pay and competition differ sharply between metros and statewide averages.",
                suggested_options=options[:4] or [location or "Remote"],
                default_if_skipped=location or "Remote",
            )
        )

    return ClarityAssessment(
        is_clear=not questions,
        reasoning="Rule-based fallback intake (LLM unavailable).",
        parsed_request=req,
        questions=questions[:3],
    )


def heuristic_resolution(
    parsed: dict[str, Any],
    questions: list[dict[str, Any]],
    answers: dict[str, str],
) -> ClarificationResolution:
    """Rule-based merge of clarifying answers, applying defaults to vague answers."""
    req = HiringRequest.model_validate(parsed)
    assumptions: list[str] = []
    disambig: dict[str, str] = {}
    original_role = req.role

    for q in questions:
        raw_ans = (answers.get(q["id"]) or "").strip()
        vague = raw_ans.lower() in VAGUE_ANSWERS
        value = q.get("default_if_skipped") if vague else raw_ans
        if vague:
            assumptions.append(
                f"No specific answer to '{q['question']}'; assumed '{value}'."
            )
        field = (q.get("field") or "").lower()
        if field == "role" and value:
            req.role = str(value)
            if not vague:
                disambig[original_role.lower()] = str(value)
        elif field == "location" and value:
            req.location = str(value).replace("Statewide ", "")
            req.country_code = _infer_country(req.location)
            req.currency = COUNTRY_CURRENCY_MAP.get(req.country_code, req.currency)
        elif field == "seniority" and value:
            for word, level in _SENIORITY_WORDS.items():
                if word in str(value).lower():
                    req.seniority = level  # type: ignore[assignment]
                    break
        elif field == "work_mode" and value:
            for mode in ("remote", "hybrid", "onsite"):
                if mode in str(value).lower():
                    req.work_mode = mode  # type: ignore[assignment]
        elif field == "currency" and value:
            req.currency = str(value).strip().upper()[:3]

    return ClarificationResolution(
        updated_request=req,
        assumptions=assumptions,
        detected_preferences={},
        confirmed_disambiguation=disambig,
    )


def template_search_plan(req: HiringRequest, tool_names: list[str], min_relevant: int) -> SearchPlan:
    key = req.role.lower().strip()
    variants = TITLE_VARIANTS.get(key) or [req.role]
    sources = []
    if "search_adzuna_jobs" in tool_names and req.country_code in ADZUNA_SUPPORTED_COUNTRIES:
        sources.append("adzuna")
    if "search_jsearch_jobs" in tool_names:
        sources.append("jsearch")
    if not sources:
        sources = ["remotive", "muse"]
    return SearchPlan(
        canonical_title=variants[0],
        title_variants=variants[:4],
        location=req.location,
        country_code=req.country_code,
        date_range_days=req.date_window_days,
        target_postings=max(15, min(req.target_postings, 350)),
        min_relevant_postings=min_relevant,
        target_currency=req.currency,
        pay_period=req.pay_period,
        work_mode=req.work_mode,
        preferred_sources=sources,
        rationale="Rule-based fallback plan (LLM unavailable): canonical title plus known synonyms.",
    )


def _tool_args(tool_name: str, plan: SearchPlan, page: int) -> dict[str, Any]:
    if tool_name == "search_adzuna_jobs":
        return {
            "query": plan.canonical_title,
            "location": plan.location,
            "country_code": plan.country_code,
            "page": page,
            "results_per_page": 50,
            "max_days_old": plan.date_range_days,
        }
    if tool_name == "search_remotive_jobs":
        return {"query": plan.canonical_title, "limit": 50}
    if tool_name == "search_jsearch_jobs":
        return {"query": plan.canonical_title, "location": plan.location,
                "country_code": plan.country_code, "page": page}
    return {"query": plan.canonical_title, "location": plan.location, "page": page}


def deterministic_tool_call(
    plan: SearchPlan,
    tool_names: list[str],
    raw_count: int,
    calls_used: int,
    budget: int,
    last_tool_content: str | None,
) -> AIMessage:
    """Paginate the primary tool deterministically until target, budget, or empty page."""
    exhausted = False
    if last_tool_content:
        try:
            last = json.loads(last_tool_content)
            exhausted = int(last.get("returned_count") or 0) == 0
        except (ValueError, TypeError):
            exhausted = False
    if raw_count >= plan.target_postings or calls_used >= min(budget, 4) or exhausted or not tool_names:
        return AIMessage(content=f"Rule-based fetch complete with {raw_count} raw postings.")
    tool_name = tool_names[0]
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": tool_name,
                "args": _tool_args(tool_name, plan, page=calls_used + 1),
                "id": f"fallback_{uuid.uuid4().hex[:8]}",
                "type": "tool_call",
            }
        ],
    )


def template_broadening(plan: SearchPlan, retry_num: int) -> BroadenedSearchPlan:
    base_words = [w for w in plan.canonical_title.split()
                  if w.lower() not in ("senior", "junior", "lead", "staff", "principal", "sr", "jr")]
    parent = " ".join(base_words) or plan.canonical_title
    family = base_words[-1] if base_words else plan.canonical_title
    if retry_num <= 1:
        variants = list(dict.fromkeys([parent, *plan.title_variants, family]))[:5]
        return BroadenedSearchPlan(
            new_title_variants=variants,
            new_location=plan.location,
            new_date_range_days=min(max(60, plan.date_range_days * 2), 120),
            extra_sources=[],
            broadening_summary=(
                f"Rule-based retry 1: removed seniority modifiers, added '{family}' family title, "
                f"widened window to {min(max(60, plan.date_range_days * 2), 120)} days."
            ),
        )
    country_name = COUNTRY_DISPLAY.get(plan.country_code, plan.location)
    return BroadenedSearchPlan(
        new_title_variants=list(dict.fromkeys([family, parent]))[:5],
        new_location=country_name,
        new_date_range_days=120,
        extra_sources=["remotive", "muse"],
        broadening_summary=(
            f"Rule-based retry 2: widened geography from '{plan.location}' to '{country_name}', "
            "used parent role family, 120-day window, and secondary public sources."
        ),
    )


def rule_based_outlook(metrics: ComputedMarketMetrics) -> HiringOutlook:
    n = metrics.relevant_count
    fresh = metrics.recency.last_7_days
    fresh_share = (fresh / n) if n else 0.0
    if n < 10:
        return HiringOutlook(
            rating="Hard to fill",
            reason=f"Only {n} matching postings: a niche, scarce talent pool with little market benchmark.",
            signals=[f"{n} relevant postings"],
        )
    if n >= 100 and fresh_share >= 0.35:
        return HiringOutlook(
            rating="Hard to fill",
            reason=f"{n} active postings with {fresh} added in the last 7 days signal intense, fast-moving demand.",
            signals=[f"{n} relevant postings", f"{fresh_share:.0%} posted in last 7 days"],
        )
    if n >= 30:
        return HiringOutlook(
            rating="Competitive",
            reason=f"{n} active postings across {len(metrics.top_employers)}+ employers chasing a similar profile.",
            signals=[f"{n} relevant postings"],
        )
    return HiringOutlook(
        rating="Favourable",
        reason=f"Moderate demand ({n} postings) means standard pay and a clear ad should attract applicants.",
        signals=[f"{n} relevant postings"],
    )


def deterministic_brief(metrics: ComputedMarketMetrics, plan: SearchPlan) -> MarketBriefLLM:
    """Template brief built purely from computed metrics (zero hallucination by construction)."""
    cur, per = plan.target_currency, plan.pay_period
    comp = metrics.compensation
    n = metrics.relevant_count
    top_skill_names = [s.canonical_skill for s in metrics.top_skills[:5]]
    outlook = rule_based_outlook(metrics)

    if comp.median is not None:
        pay_sentence = (
            f"Employer-disclosed pay ({comp.disclosed_count} postings, {comp.disclosed_share_pct:.1f}% disclosure) "
            f"has a median of {format_money(comp.median, cur, per)}."
        )
        band = f"{format_money(comp.p25, cur, per)} – {format_money(comp.p75, cur, per)} (P25–P75)"
    else:
        pay_sentence = "Too few postings disclose pay to benchmark compensation reliably."
        band = "Insufficient employer-disclosed pay data; validate with client benchmarks."

    summary = (
        f"We found {n} relevant active postings for {plan.canonical_title} in {plan.location}. "
        f"{pay_sentence} "
        + (f"Top requested skills are {', '.join(top_skill_names[:3])}." if top_skill_names else "")
    ).strip()

    demand_ids = [e.posting_id for e in metrics.evidence_index[:5]]
    insights = [
        MarketInsight(
            dimension="Demand & Volume",
            finding=(
                f"{n} relevant postings; {metrics.recency.last_7_days} posted in the last 7 days"
                + (f"; top employer {metrics.top_employers[0].company} has {metrics.top_employers[0].count}."
                   if metrics.top_employers else ".")
            ),
            confidence=metrics.demand_confidence,
            confidence_reason=metrics.confidence_justification.get("Demand & Volume", ""),
            postings_count=n,
            sample_posting_ids=demand_ids,
        ),
        MarketInsight(
            dimension="Compensation",
            finding=pay_sentence,
            confidence=metrics.compensation_confidence,
            confidence_reason=metrics.confidence_justification.get("Compensation", ""),
            postings_count=comp.disclosed_count,
            sample_posting_ids=comp.sample_posting_ids[:5],
        ),
    ]
    if metrics.top_skills:
        lead = metrics.top_skills[0]
        insights.append(
            MarketInsight(
                dimension="Skills",
                finding=f"{lead.canonical_skill} is the most requested skill ({lead.count} postings, {lead.share_pct:.1f}%).",
                confidence=metrics.skills_confidence,
                confidence_reason=metrics.confidence_justification.get("Skills", ""),
                postings_count=lead.count,
                sample_posting_ids=lead.sample_posting_ids[:5],
            )
        )
    else:
        insights.append(
            MarketInsight(
                dimension="Skills",
                finding="No recurring skills could be extracted from the available postings.",
                confidence="Low",
                confidence_reason="No skill evidence.",
                postings_count=0,
                sample_posting_ids=[],
            )
        )

    tips = []
    if comp.disclosed_share_pct < 30:
        tips.append("Publish a salary range: most competing ads hide pay, so transparency stands out.")
    if metrics.work_mode_breakdown.get("remote", 0) or metrics.work_mode_breakdown.get("hybrid", 0):
        tips.append("Call out remote/hybrid flexibility in the title or first line of the ad.")
    tips.append(f"Use the standard title '{plan.canonical_title}' to match candidate search terms.")

    return MarketBriefLLM(
        summary=summary,
        insights=insights,
        recommendations=MarketRecommendations(
            suggested_job_title=plan.canonical_title,
            salary_band=band,
            top_skills_to_lead_with=top_skill_names or [plan.canonical_title],
            ad_positioning_tips=tips[:3],
        ),
        hiring_outlook=outlook,
    )
