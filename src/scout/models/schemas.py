"""Typed Pydantic v2 schemas for every stage of the Talent Market Scout Agent."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

ConfidenceLevel = Literal["High", "Medium", "Low"]
OutlookRating = Literal["Favourable", "Competitive", "Hard to fill"]
PayPeriod = Literal["annual", "hourly"]
WorkMode = Literal["remote", "hybrid", "onsite", "any", "unspecified"]
SeniorityLevel = Literal[
    "intern", "junior", "mid", "senior", "staff", "lead", "executive", "any", "unspecified"
]


# ---------------------------------------------------------------------------
# 1. Request & Clarification Schemas (Step 1 & Step 2 HITL)
# ---------------------------------------------------------------------------


class HiringRequest(BaseModel):
    """Normalized hiring request captured from user input and clarifications."""

    raw_query: str = Field(default="", description="Original user request string.")
    role: str = Field(..., description="Canonical or user-specified role title.")
    location: str = Field(..., description="Target city, state, country, or 'Remote'.")
    country_code: str = Field(
        default="us",
        description="Two-letter lowercase ISO country code supported by jobs APIs (e.g. us, in, gb).",
    )
    seniority: SeniorityLevel = Field(default="any")
    work_mode: WorkMode = Field(default="any")
    currency: str = Field(
        default="USD", description="3-letter ISO currency code (USD, INR, GBP, EUR, CAD, AUD)."
    )
    pay_period: PayPeriod = Field(default="annual")
    target_postings: int = Field(default=100, ge=10, le=400)
    date_window_days: int = Field(default=30, ge=7, le=90)

    @field_validator("country_code")
    @classmethod
    def normalize_country(cls, v: str) -> str:
        cleaned = (v or "us").strip().lower()
        aliases = {
            "usa": "us",
            "united states": "us",
            "india": "in",
            "uk": "gb",
            "united kingdom": "gb",
            "canada": "ca",
            "germany": "de",
            "australia": "au",
            "singapore": "sg",
            "france": "fr",
            "netherlands": "nl",
        }
        return aliases.get(cleaned, cleaned[:2] if len(cleaned) >= 2 else "us")

    @field_validator("currency")
    @classmethod
    def normalize_currency(cls, v: str) -> str:
        return (v or "USD").strip().upper()[:3]


class ClarifyingQuestion(BaseModel):
    """A single targeted clarifying question presented during HITL Pause #1."""

    id: str = Field(..., description="Short snake_case identifier, e.g. 'role_specialization'.")
    field: str = Field(
        ..., description="Target field clarified: role, location, seniority, work_mode, or currency."
    )
    question: str = Field(..., description="Concise question a CSM can answer in seconds.")
    reason: str = Field(..., description="Why this clarification changes market search results.")
    suggested_options: list[str] = Field(
        default_factory=list, description="2-4 quick-pick options for the user."
    )
    default_if_skipped: str = Field(
        ..., description="Sensible default assumed if the user gives a vague or blank answer."
    )


class ClarityAssessment(BaseModel):
    """LLM structured output deciding whether to pause for clarification or proceed."""

    is_clear: bool = Field(
        ...,
        description="True if role and location are specific enough to gather accurate market postings.",
    )
    reasoning: str = Field(..., description="Short justification for the clarity decision.")
    parsed_request: HiringRequest = Field(
        ..., description="Best-effort parsed request before clarification."
    )
    questions: list[ClarifyingQuestion] = Field(
        default_factory=list,
        description="1 to 3 targeted clarifying questions if is_clear is False; empty if True.",
    )

    @field_validator("questions")
    @classmethod
    def cap_questions(cls, v: list[ClarifyingQuestion]) -> list[ClarifyingQuestion]:
        return v[:3]


class ClarificationResolution(BaseModel):
    """LLM structured output reconciling user answers (including vague answers) into a clean request."""

    updated_request: HiringRequest
    assumptions: list[str] = Field(
        default_factory=list,
        description="Explicit assumptions made when answers were vague, partial, or skipped.",
    )
    detected_preferences: dict[str, Any] = Field(
        default_factory=dict,
        description="Long-term preferences to save in LangGraph Store (e.g. currency, pay_period, work_mode).",
    )
    confirmed_disambiguation: dict[str, str] = Field(
        default_factory=dict,
        description="Optional role/location disambiguation mapping to remember (e.g. {'engineer': 'Software Engineer'}).",
    )


# ---------------------------------------------------------------------------
# 2. Search Planning & Broadening Schemas (Step 3 + HITL Pause #2)
# ---------------------------------------------------------------------------


class SearchPlan(BaseModel):
    """Structured search plan reviewed in optional HITL Pause #2 before tool execution."""

    canonical_title: str = Field(..., description="Primary normalized job title.")
    title_variants: list[str] = Field(
        ..., min_length=1, max_length=5, description="2-4 realistic job title search variants."
    )
    location: str = Field(..., description="Geographic query passed to jobs APIs.")
    country_code: str = Field(default="us", description="Two-letter country code for Adzuna/JSearch.")
    date_range_days: int = Field(default=30, ge=7, le=120)
    target_postings: int = Field(default=100, ge=15, le=350)
    min_relevant_postings: int = Field(
        default=15, ge=5, le=100, description="Threshold below which search broadens (up to 2x)."
    )
    target_currency: str = Field(default="USD")
    pay_period: PayPeriod = Field(default="annual")
    work_mode: WorkMode = Field(default="any")
    preferred_sources: list[str] = Field(
        default_factory=lambda: ["adzuna"],
        description="Ordered jobs API tools to consult (adzuna, jsearch, remotive, muse).",
    )
    rationale: str = Field(..., description="Brief explanation of search strategy.")


class BroadenedSearchPlan(BaseModel):
    """LLM-generated broadened search parameters when too few relevant postings are found."""

    new_title_variants: list[str] = Field(..., min_length=1, max_length=5)
    new_location: str = Field(...)
    new_date_range_days: int = Field(..., ge=14, le=180)
    extra_sources: list[str] = Field(default_factory=list)
    broadening_summary: str = Field(
        ..., description="Human-readable summary of what was broadened for Run Notes."
    )


# ---------------------------------------------------------------------------
# 3. Job Posting & Parallel Batch Analysis Schemas (Step 3 & Step 4)
# ---------------------------------------------------------------------------


class JobPosting(BaseModel):
    """Normalized job posting record with full provenance back to its source API."""

    posting_id: str = Field(..., description="Deterministic local ID (P001, P002, ...).")
    source: str = Field(..., description="API source: adzuna, jsearch, remotive, or muse.")
    source_id: str = Field(..., description="Provider-specific unique ID.")
    title: str
    company: str = Field(default="Undisclosed Employer")
    location: str = Field(default="Unspecified")
    country_code: str = Field(default="us")
    url: str = Field(default="")
    posted_at: str | None = Field(default=None, description="ISO-8601 date string if available.")
    age_days: int | None = Field(default=None)
    description: str = Field(default="")
    salary_min: float | None = Field(default=None)
    salary_max: float | None = Field(default=None)
    salary_currency: str | None = Field(default=None)
    salary_period: str | None = Field(default=None)
    salary_is_predicted: bool = Field(
        default=False,
        description="True when salary comes from API estimation (e.g. Adzuna salary_is_predicted='1') rather than employer disclosure.",
    )
    raw_salary_text: str | None = Field(default=None)
    work_mode_hint: str | None = Field(default=None)
    query_used: str | None = Field(default=None)


class PostingExtraction(BaseModel):
    """Per-posting structured semantic extraction returned by a batch worker LLM."""

    posting_id: str
    is_relevant: bool = Field(
        ..., description="False if this posting is for a clearly unrelated occupation."
    )
    relevance_reason: str = Field(
        default="", description="Short reason if filtered out (or brief match note)."
    )
    skills: list[str] = Field(
        default_factory=list,
        description="Distinct technical & domain skills explicitly requested in this posting (max 15).",
    )
    work_mode: Literal["remote", "hybrid", "onsite", "unspecified"] = Field(default="unspecified")
    seniority: Literal["intern", "junior", "mid", "senior", "lead", "unspecified"] = Field(
        default="unspecified"
    )
    extracted_salary_text: str | None = Field(
        default=None,
        description="Exact verbatim salary snippet from description ONLY if pay is stated in text.",
    )


class BatchLLMOutput(BaseModel):
    """Structured output returned by the LLM for a single batch of postings."""

    extractions: list[PostingExtraction]
    batch_observations: list[str] = Field(
        default_factory=list,
        description="1-3 concise qualitative patterns noticed across this batch.",
    )


class BatchAnalysisResult(BaseModel):
    """Wrapper stored in state after each parallel Send() analyze_batch worker completes."""

    batch_index: int
    total_batches: int
    extractions: list[PostingExtraction] = Field(default_factory=list)
    batch_observations: list[str] = Field(default_factory=list)
    model_used: str = Field(default="")
    fallback_triggered: bool = Field(default=False)
    error: str | None = Field(default=None)


class SkillAliasMapping(BaseModel):
    """LLM canonicalization output mapping raw skill spelling variants to canonical names."""

    aliases: dict[str, str] = Field(
        default_factory=dict,
        description="Mapping from raw skill variant (lowercase) to canonical display skill name.",
    )


# ---------------------------------------------------------------------------
# 4. Deterministic Computed Metrics & Traceable Evidence (Step 4 Reduce)
# ---------------------------------------------------------------------------


class EmployerCount(BaseModel):
    company: str
    count: int
    share_pct: float
    sample_posting_ids: list[str] = Field(default_factory=list)


class RecencyBreakdown(BaseModel):
    last_7_days: int = 0
    days_8_to_14: int = 0
    days_15_to_30: int = 0
    older_than_30_days: int = 0
    unknown_date: int = 0


class CompensationStats(BaseModel):
    currency: str
    period: PayPeriod
    disclosed_count: int = 0
    disclosed_share_pct: float = 0.0
    predicted_only_count: int = 0
    min_val: float | None = None
    p25: float | None = None
    median: float | None = None
    p75: float | None = None
    max_val: float | None = None
    predicted_median: float | None = None
    salary_buckets: list[dict[str, Any]] = Field(default_factory=list)
    sample_posting_ids: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    confidence_tag: ConfidenceLevel = "Low"


class SkillCount(BaseModel):
    canonical_skill: str
    count: int
    share_pct: float
    merged_variants: list[str] = Field(default_factory=list)
    sample_posting_ids: list[str] = Field(default_factory=list)


class PostingEvidence(BaseModel):
    posting_id: str
    title: str
    company: str
    location: str
    url: str
    source: str
    posted_at: str | None = None
    normalized_salary_display: str | None = None
    is_disclosed_salary: bool = False
    work_mode: str = "unspecified"
    skills: list[str] = Field(default_factory=list)


class ComputedMarketMetrics(BaseModel):
    """100% deterministic analytics computed over all relevant deduplicated postings."""

    total_fetched: int = 0
    duplicates_removed: int = 0
    irrelevant_filtered: int = 0
    relevant_count: int = 0
    postings_with_skills: int = 0
    batches_processed: int = 0
    recency: RecencyBreakdown = Field(default_factory=RecencyBreakdown)
    unique_employers_count: int = 0
    top_employers: list[EmployerCount] = Field(default_factory=list)
    compensation: CompensationStats
    top_skills: list[SkillCount] = Field(default_factory=list)
    work_mode_breakdown: dict[str, int] = Field(default_factory=dict)
    seniority_breakdown: dict[str, int] = Field(default_factory=dict)
    source_breakdown: dict[str, int] = Field(default_factory=dict)
    demand_confidence: ConfidenceLevel = "Low"
    skills_confidence: ConfidenceLevel = "Low"
    compensation_confidence: ConfidenceLevel = "Low"
    confidence_justification: dict[str, str] = Field(default_factory=dict)
    newly_learned_aliases: dict[str, str] = Field(default_factory=dict)
    evidence_index: list[PostingEvidence] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 5. Final Structured Market Brief (Step 5 — JSON + Markdown)
# ---------------------------------------------------------------------------


class MarketInsight(BaseModel):
    dimension: Literal["Demand & Volume", "Compensation", "Skills", "Market Context"]
    finding: str = Field(..., description="Specific, evidence-grounded insight for a client.")
    confidence: ConfidenceLevel
    confidence_reason: str = Field(..., description="Why this confidence tag was assigned.")
    postings_count: int = Field(
        ..., ge=0, description="Exact count of real postings backing this insight."
    )
    sample_posting_ids: list[str] = Field(
        default_factory=list, description="Traceable posting IDs (e.g. ['P001', 'P004'])."
    )


class MarketRecommendations(BaseModel):
    suggested_job_title: str
    salary_band: str = Field(
        ..., description="Recommended pay range in target currency/period, or caveat if undisclosed."
    )
    top_skills_to_lead_with: list[str] = Field(..., min_length=1, max_length=8)
    ad_positioning_tips: list[str] = Field(
        default_factory=list,
        description="2-3 practical job-ad optimization tips for a Joveo CSM.",
    )


class HiringOutlook(BaseModel):
    rating: OutlookRating
    reason: str = Field(..., description="Exactly one concise line explaining the rating.")
    signals: list[str] = Field(default_factory=list)


class MarketBriefLLM(BaseModel):
    """Subset synthesized by the LLM via .with_structured_output(), strictly grounded in metrics."""

    summary: str = Field(..., description="2-3 concise executive sentences on the market.")
    insights: list[MarketInsight] = Field(..., min_length=3, max_length=8)
    recommendations: MarketRecommendations
    hiring_outlook: HiringOutlook


class RunNotes(BaseModel):
    clarifying_questions: list[dict[str, Any]] = Field(default_factory=list)
    postings_fetched: int = 0
    duplicates_removed: int = 0
    irrelevant_filtered: int = 0
    postings_analyzed: int = 0
    batches_processed: int = 0
    search_retries: int = 0
    broadening_steps: list[str] = Field(default_factory=list)
    sources_used: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    memory_applied: list[str] = Field(default_factory=list)
    api_warnings: list[str] = Field(default_factory=list)
    llm_fallbacks: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Complete, traceable Talent Market Brief serialized to JSON and rendered to Markdown."""

    role: str
    location: str
    country_code: str
    target_currency: str
    pay_period: PayPeriod
    generated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    summary: str
    insights: list[MarketInsight]
    recommendations: MarketRecommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    metrics: ComputedMarketMetrics


# ---------------------------------------------------------------------------
# 6. 3-Tier Context Memory Layer Schemas (LangGraph Store)
# ---------------------------------------------------------------------------


class UserPreferences(BaseModel):
    """Tier 1 Memory: Persistent user/CSM preferences recalled across runs."""

    preferred_currency: str | None = None
    preferred_pay_period: PayPeriod | None = None
    preferred_work_mode: WorkMode | None = None
    default_date_window_days: int | None = None
    default_target_postings: int | None = None
    require_plan_approval: bool | None = None
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class EpisodicBriefRecord(BaseModel):
    """Tier 2 Memory: Compact historical snapshot of a completed market brief."""

    run_id: str
    role: str
    location: str
    country_code: str
    currency: str
    pay_period: PayPeriod
    relevant_postings: int
    median_salary: float | None = None
    disclosed_share_pct: float = 0.0
    top_skills: list[str] = Field(default_factory=list)
    hiring_outlook: OutlookRating
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class DisambiguationRecord(BaseModel):
    """Tier 3 Memory: Confirmed disambiguation for an ambiguous role/location shorthand."""

    ambiguous_term: str
    resolved_value: str
    field: Literal["role", "location"]
    confirmed_count: int = 1
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class MemoryContext(BaseModel):
    """Hydrated 3-tier memory snapshot injected into graph state at run start."""

    user_id: str = "default"
    preferences: UserPreferences = Field(default_factory=UserPreferences)
    relevant_past_runs: list[EpisodicBriefRecord] = Field(default_factory=list)
    disambiguations: dict[str, DisambiguationRecord] = Field(default_factory=dict)
    learned_skill_aliases: dict[str, str] = Field(default_factory=dict)
    applied_notes: list[str] = Field(default_factory=list)
