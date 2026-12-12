"""End-to-end LangGraph StateGraph tests: HITL interrupts, Send() >200 batching, retries & fallback."""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from scout.config import Settings
from scout.llm.client import LLMRouter, StructuredCallResult, ToolCallResult
from scout.models.schemas import (
    BatchLLMOutput,
    BroadenedSearchPlan,
    ClarificationResolution,
    ClarifyingQuestion,
    ClarityAssessment,
    HiringOutlook,
    HiringRequest,
    MarketBriefLLM,
    MarketInsight,
    MarketRecommendations,
    PostingExtraction,
    SearchPlan,
    SkillAliasMapping,
)
from scout.service import ScoutService


def _make_fake_postings(count: int, role: str = "Data Analyst", location: str = "Bangalore", currency: str = "INR") -> list[dict[str, Any]]:
    postings = []
    base = 800_000.0 if currency == "INR" else 95_000.0
    step = 25_000.0 if currency == "INR" else 1_500.0
    for i in range(1, count + 1):
        disclosed = (i % 2 == 1)
        sal_min = base + (i % 15) * step if disclosed else None
        sal_max = (sal_min + 2 * step) if sal_min else None
        postings.append(
            {
                "posting_id": "",
                "source": "mock_jobs",
                "source_id": f"job-{i}",
                "title": f"{role} Track {i}" if i % 10 else f"Senior {role} Track {i}",
                "company": f"Employer {(i % 25) + 1}",
                "location": location,
                "country_code": "in" if currency == "INR" else "us",
                "url": f"https://jobs.example.com/{i}",
                "posted_at": "2026-12-10T00:00:00Z",
                "age_days": (i % 20) + 1,
                "description": "Requires SQL, Python, Postgres, PostgreSQL, Power BI, and Tableau.",
                "salary_min": sal_min,
                "salary_max": sal_max,
                "salary_currency": currency if disclosed else None,
                "salary_period": "annual" if disclosed else None,
                "salary_is_predicted": False,
                "raw_salary_text": None,
                "work_mode_hint": "hybrid" if i % 3 == 0 else "onsite",
                "query_used": f"mock:{role}@{location}",
            }
        )
    return postings


def _make_mock_tool(postings_to_return: list[dict[str, Any]]):
    call_counter = {"n": 0}

    @tool(response_format="content_and_artifact")
    def mock_search_jobs(query: str, location: str = "", page: int = 1) -> tuple[str, dict[str, Any]]:
        """Mock jobs search tool for deterministic unit tests."""
        call_counter["n"] += 1
        # Return all configured postings on page 1, empty on subsequent pages
        batch = postings_to_return if page == 1 else []
        summary = json.dumps({"status": "ok", "returned_count": len(batch), "page": page})
        return summary, {"provider": "mock_jobs", "postings": batch, "warning": None}

    return mock_search_jobs, call_counter


class FakeLLMRouter(LLMRouter):
    """Deterministic test double for LLMRouter exercising real Pydantic schemas and fallback logic."""

    def __init__(self, *, ambiguous: bool = False, simulate_fallback: bool = False, role: str = "Data Analyst", location: str = "Bangalore", currency: str = "INR") -> None:
        super().__init__(settings=Settings(_env_file=None))
        self.ambiguous = ambiguous
        self.simulate_fallback = simulate_fallback
        self.role = role
        self.location = location
        self.currency = currency
        self.batch_calls = 0

    def invoke_structured(self, schema, messages, tier="fast") -> StructuredCallResult:
        fb = self.simulate_fallback
        fb_reason = "gemini:test failed (ValueError: malformed json)" if fb else None
        model_used = "claude:fallback-test" if fb else "gemini:primary-test"

        if schema is ClarityAssessment:
            cc = "in" if self.currency == "INR" else "us"
            req = HiringRequest(
                raw_query=messages[-1].content,
                role=self.role,
                location=self.location,
                country_code=cc,
                currency=self.currency,
            )
            questions = (
                [
                    ClarifyingQuestion(
                        id="role_specialization",
                        field="role",
                        question="Which engineering specialization are you hiring for?",
                        reason="Software, civil, and mechanical markets differ dramatically.",
                        suggested_options=["Software Engineer", "Civil Engineer", "Mechanical Engineer"],
                        default_if_skipped="Software Engineer",
                    ),
                    ClarifyingQuestion(
                        id="city_scope",
                        field="location",
                        question="Are you targeting a specific Texas metro or statewide?",
                        reason="Austin pay differs from statewide Texas benchmarks.",
                        suggested_options=["Austin, TX", "Dallas, TX", "Statewide Texas"],
                        default_if_skipped="Texas",
                    ),
                ]
                if self.ambiguous
                else []
            )
            return StructuredCallResult(
                data=ClarityAssessment(
                    is_clear=not self.ambiguous,
                    reasoning="Ambiguous role and state-level location." if self.ambiguous else "Role and city are clear.",
                    parsed_request=req,
                    questions=questions,
                ),
                model_used=model_used,
                fallback_triggered=fb,
                fallback_reason=fb_reason,
            )

        if schema is ClarificationResolution:
            content = str(messages[-1].content)
            vague = "idk" in content.lower() or "whatever" in content.lower()
            resolved_role = "Software Engineer"
            resolved_loc = "Texas" if vague else "Austin, TX"
            assumptions = (
                ["User provided vague clarifying answers; defaulted to Software Engineer across Texas."]
                if vague
                else []
            )
            return StructuredCallResult(
                data=ClarificationResolution(
                    updated_request=HiringRequest(
                        role=resolved_role,
                        location=resolved_loc,
                        country_code="us",
                        currency="USD",
                    ),
                    assumptions=assumptions,
                    detected_preferences={"preferred_currency": "USD"},
                    confirmed_disambiguation={"engineer": "Software Engineer"},
                ),
                model_used=model_used,
            )

        if schema is SearchPlan:
            cc = "in" if self.currency == "INR" else "us"
            return StructuredCallResult(
                data=SearchPlan(
                    canonical_title=self.role if not self.ambiguous else "Software Engineer",
                    title_variants=[self.role if not self.ambiguous else "Software Engineer", "Analytics Specialist"],
                    location=self.location,
                    country_code=cc,
                    date_range_days=30,
                    target_postings=250,
                    min_relevant_postings=15,
                    target_currency=self.currency,
                    pay_period="annual",
                    preferred_sources=["mock_jobs"],
                    rationale="Direct query across primary jobs tool.",
                ),
                model_used=model_used,
            )

        if schema is BroadenedSearchPlan:
            return StructuredCallResult(
                data=BroadenedSearchPlan(
                    new_title_variants=["Engineer", "Technical Specialist"],
                    new_location="United States",
                    new_date_range_days=90,
                    extra_sources=["mock_jobs"],
                    broadening_summary="Expanded title variants and geography to national scope (90d).",
                ),
                model_used=model_used,
            )

        if schema is BatchLLMOutput:
            self.batch_calls += 1
            text = str(messages[-1].content)
            pids = re.findall(r'"posting_id":\s*"(P\d+)"', text)
            extractions = [
                PostingExtraction(
                    posting_id=pid,
                    is_relevant=True,
                    relevance_reason="Matches target role",
                    skills=["SQL", "Python", "Postgres", "PostgreSQL", "Power BI"],
                    work_mode="hybrid",
                    seniority="mid",
                )
                for pid in pids
            ]
            return StructuredCallResult(
                data=BatchLLMOutput(
                    extractions=extractions,
                    batch_observations=["Strong SQL and Python demand across postings."],
                ),
                model_used=model_used,
                fallback_triggered=fb,
                fallback_reason=fb_reason,
            )

        if schema is SkillAliasMapping:
            return StructuredCallResult(data=SkillAliasMapping(aliases={}), model_used=model_used)

        if schema is MarketBriefLLM:
            text = str(messages[-1].content)
            rel_match = re.search(r'"relevant_count":\s*(\d+)', text)
            rel_count = int(rel_match.group(1)) if rel_match else 0
            disc_match = re.search(r'"disclosed_count":\s*(\d+)', text)
            disc_count = int(disc_match.group(1)) if disc_match else 0
            return StructuredCallResult(
                data=MarketBriefLLM(
                    summary=f"Analyzed {rel_count} relevant active postings for this talent market. SQL and Python lead employer requirements.",
                    insights=[
                        MarketInsight(
                            dimension="Demand & Volume",
                            finding=f"Found {rel_count} active relevant postings across hiring employers.",
                            confidence="High" if rel_count >= 30 else "Low",
                            confidence_reason="Based on relevant posting count.",
                            postings_count=rel_count,
                            sample_posting_ids=["P001", "P002"] if rel_count >= 2 else [],
                        ),
                        MarketInsight(
                            dimension="Compensation",
                            finding=f"{disc_count} postings disclose pay transparently.",
                            confidence="High" if disc_count >= 15 else "Low",
                            confidence_reason="Based on disclosed salary count.",
                            postings_count=disc_count,
                            sample_posting_ids=["P001"] if disc_count >= 1 else [],
                        ),
                        MarketInsight(
                            dimension="Skills",
                            finding="SQL, Python, PostgreSQL, and Power BI are the dominant required skills.",
                            confidence="High" if rel_count >= 25 else "Low",
                            confidence_reason="Consistent across batches.",
                            postings_count=rel_count,
                            sample_posting_ids=["P001"] if rel_count >= 1 else [],
                        ),
                    ],
                    recommendations=MarketRecommendations(
                        suggested_job_title=self.role,
                        salary_band="Aligned with observed P25–P75 range",
                        top_skills_to_lead_with=["SQL", "Python", "PostgreSQL", "Power BI"],
                        ad_positioning_tips=["Include salary range in ad copy to lift apply rate."],
                    ),
                    hiring_outlook=HiringOutlook(
                        rating="Competitive",
                        reason="Multiple active employers compete for overlapping SQL/Python talent.",
                        signals=["Broad employer demand"],
                    ),
                ),
                model_used=model_used,
                fallback_triggered=fb,
                fallback_reason=fb_reason,
            )

        raise AssertionError(f"Unexpected schema {schema}")

    def invoke_with_tools(self, tools, messages) -> ToolCallResult:
        # First turn: issue 1 tool call; second turn (after ToolMessage): stop!
        has_tool_msg = any(getattr(m, "type", "") == "tool" for m in messages)
        if not has_tool_msg:
            msg = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": tools[0].name,
                        "args": {"query": self.role, "location": self.location, "page": 1},
                        "id": "call_mock_1",
                        "type": "tool_call",
                    }
                ],
            )
        else:
            msg = AIMessage(content="Fetched available postings cleanly.")
        return ToolCallResult(message=msg, model_used="gemini:primary-test")


def test_clear_request_with_plan_approval_and_memory_persistence(tmp_path):
    mock_tool, _ = _make_mock_tool(_make_fake_postings(35, role="Data Analyst", location="Bangalore", currency="INR"))
    settings = Settings(_env_file=None, data_dir=tmp_path, batch_size=20)
    router = FakeLLMRouter(ambiguous=False, role="Data Analyst", location="Bangalore", currency="INR")
    svc = ScoutService(settings=settings, llm_router=router, tools=[mock_tool], use_memory_backends=False)

    # Clear request -> skips Pause #1, pauses at HITL Pause #2 (plan_approval)
    res1 = svc.start_run("Data Analyst, Bangalore", user_id="rahul", require_plan_approval=True)
    assert res1["status"] == "paused"
    assert res1["interrupt"]["pause_type"] == "plan_approval"

    # Edit currency to USD at Pause #2 -> should persist to Tier 1 Store!
    res2 = svc.resume_run(res1["thread_id"], {"approved": True, "edited_plan": {"target_currency": "USD"}})
    assert res2["status"] == "completed"
    brief = res2["market_brief"]
    assert brief["target_currency"] == "USD"
    assert brief["metrics"]["relevant_count"] == 35
    assert brief["metrics"]["batches_processed"] == 2  # 35 / 20 = 2 parallel Send() batches!
    assert "Talent Market Brief:" in res2["brief_markdown"]

    # Verify 3-tier memory recorded both Tier 1 preference & Tier 2 episodic brief
    mem = svc.memory.inspect_memory("rahul")
    assert mem["tier1_preferences"]["preferred_currency"] == "USD"
    assert len(mem["tier2_episodic_runs"]) == 1


def test_ambiguous_request_pauses_and_handles_vague_answers_without_looping(tmp_path):
    mock_tool, _ = _make_mock_tool(_make_fake_postings(25, role="Software Engineer", location="Texas", currency="USD"))
    settings = Settings(_env_file=None, data_dir=tmp_path, batch_size=25)
    router = FakeLLMRouter(ambiguous=True, role="Engineer", location="Texas", currency="USD")
    svc = ScoutService(settings=settings, llm_router=router, tools=[mock_tool], use_memory_backends=True)

    # Triggers Pause #1 (clarification)
    res1 = svc.start_run("Engineer, Texas", user_id="u_vague", require_plan_approval=False)
    assert res1["status"] == "paused"
    assert res1["interrupt"]["pause_type"] == "clarification"
    assert 1 <= len(res1["interrupt"]["questions"]) <= 3

    # User gives vague answers ("idk whatever") -> resumes cleanly & logs assumptions
    res2 = svc.resume_run(
        res1["thread_id"],
        {"answers": {"role_specialization": "idk whatever", "city_scope": ""}},
    )
    assert res2["status"] == "completed"
    rn = res2["market_brief"]["run_notes"]
    assert len(rn["clarifying_questions"]) == 2
    assert any("vague" in a.lower() for a in rn["assumptions"])
    # Disambiguation saved to Tier 3 Store!
    assert "engineer" in svc.memory.get_disambiguations("u_vague")


def test_retry_cap_strictly_at_most_two_and_zero_postings_graceful(tmp_path):
    # Tool returns 0 postings every time -> must broaden exactly 2x, then complete gracefully!
    mock_tool, _ = _make_mock_tool([])
    settings = Settings(_env_file=None, data_dir=tmp_path, min_relevant_postings=15, max_search_retries=2)
    router = FakeLLMRouter(ambiguous=False, role="Quantum Architect", location="Boise, ID", currency="USD")
    svc = ScoutService(settings=settings, llm_router=router, tools=[mock_tool], use_memory_backends=True)

    res = svc.start_run("Quantum Architect, Boise, ID", require_plan_approval=False)
    assert res["status"] == "completed"
    rn = res["market_brief"]["run_notes"]
    assert rn["search_retries"] == 2
    assert len(rn["broadening_steps"]) == 2
    assert res["market_brief"]["metrics"]["relevant_count"] == 0
    assert res["market_brief"]["metrics"]["demand_confidence"] == "Low"


def test_over_200_postings_parallel_send_batching_and_fallback_logging(tmp_path):
    # 240 postings with batch_size=30 -> 8 concurrent LangGraph Send() workers!
    mock_tool, _ = _make_mock_tool(_make_fake_postings(240, role="Data Engineer", location="Austin, TX", currency="USD"))
    settings = Settings(_env_file=None, data_dir=tmp_path, batch_size=30, max_concurrency=4)
    router = FakeLLMRouter(
        ambiguous=False,
        simulate_fallback=True,
        role="Data Engineer",
        location="Austin, TX",
        currency="USD",
    )
    svc = ScoutService(settings=settings, llm_router=router, tools=[mock_tool], use_memory_backends=True)

    res = svc.start_run("Data Engineer, Austin, TX", require_plan_approval=False)
    assert res["status"] == "completed"
    metrics = res["market_brief"]["metrics"]
    assert metrics["relevant_count"] == 240
    assert metrics["batches_processed"] == 8
    assert router.batch_calls == 8
    # Exact PostgreSQL count must be 240 (NOT 480 even though each posting listed Postgres + PostgreSQL!)
    pg = next(s for s in metrics["top_skills"] if s["canonical_skill"] == "PostgreSQL")
    assert pg["count"] == 240
    assert metrics["compensation"]["disclosed_count"] == 120
    assert metrics["compensation"]["median"] is not None
    assert len(res["market_brief"]["run_notes"]["llm_fallbacks"]) > 0


def test_cross_run_memory_recall_applies_preferences_and_episodic_context(tmp_path):
    """Verify Run 2 recalls Tier 1 currency preference and Tier 2 episodic brief from Run 1."""
    mock_tool, _ = _make_mock_tool(
        _make_fake_postings(25, role="Data Analyst", location="Bangalore", currency="INR")
    )
    settings = Settings(_env_file=None, data_dir=tmp_path, batch_size=25)
    router = FakeLLMRouter(ambiguous=False, role="Data Analyst", location="Bangalore", currency="USD")
    svc = ScoutService(settings=settings, llm_router=router, tools=[mock_tool], use_memory_backends=False)

    # Pre-seed user preference in Tier 1 Store as INR
    svc.memory.update_preferences("repeat_csm", {"preferred_currency": "INR", "preferred_pay_period": "annual"})

    # Run 1 (no currency mentioned in query) -> must automatically apply INR from LangGraph Store!
    r1 = svc.start_run("Data Analyst, Bangalore", user_id="repeat_csm", require_plan_approval=False)
    assert r1["status"] == "completed"
    assert r1["market_brief"]["target_currency"] == "INR"
    assert any("INR" in note for note in r1["market_brief"]["run_notes"]["memory_applied"])

    # Run 2 for related query -> must recall Run 1 as Tier 2 episodic context!
    r2 = svc.start_run("Senior Data Analyst, Bangalore", user_id="repeat_csm", require_plan_approval=False)
    assert r2["status"] == "completed"
    recalled = r2["memory_context"]["relevant_past_runs"]
    assert len(recalled) >= 1
    assert recalled[0]["role"] == "Data Analyst"

