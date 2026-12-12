"""Tests for the Context Chain FIFO queue, transactional Memory Write Queue,
total-LLM-outage rule-based fallbacks, plan date-window enforcement, and Skills count alignment.
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from scout.config import Settings
from scout.llm.client import LLMRouter, ToolCallResult
from scout.memory.context_chain import (
    CLEAR_TOKEN,
    MAX_CONTEXT_FRAMES,
    context_chain_reducer,
    make_frame,
    make_memory_event,
    memory_queue_reducer,
    render_context_chain,
)
from scout.memory.store import (
    ContextMemoryService,
    close_memory_store,
    compute_historical_delta,
    create_memory_store,
)
from scout.models.schemas import EpisodicBriefRecord
from scout.service import ScoutService
from tests.test_graph_flow import FakeLLMRouter, _make_fake_postings


class TotalOutageLLMRouter(LLMRouter):
    """Simulates every configured LLM provider failing simultaneously."""

    def __init__(self) -> None:
        super().__init__(settings=Settings(_env_file=None))

    def invoke_structured(self, schema, messages, tier="fast"):
        raise RuntimeError(f"Simulated total LLM outage on {schema.__name__}")

    def invoke_with_tools(self, tools, messages) -> ToolCallResult:
        raise RuntimeError("Simulated total LLM outage on tool calling")


def test_context_chain_fifo_bounded_with_rolling_digest():
    chain: list[dict[str, Any]] = []
    for i in range(MAX_CONTEXT_FRAMES + 5):
        chain = context_chain_reducer(chain, [make_frame(f"node_{i}", f"step {i}", facts={"idx": i})])

    assert len(chain) == MAX_CONTEXT_FRAMES
    # Pinned #0 rolling digest compresses the evicted older frames instead of losing them silently
    assert chain[0]["kind"] == "digest"
    assert chain[0]["seq"] == 0
    assert chain[0]["facts"]["evicted_frames"] == 6
    assert chain[-1]["seq"] == MAX_CONTEXT_FRAMES + 5
    rendered = render_context_chain(chain, max_frames=4)
    assert "[DIGEST]" in rendered
    assert f"#{MAX_CONTEXT_FRAMES + 5}" in rendered


def test_semantic_episodic_recall_and_historical_delta():
    store = create_memory_store(":memory:")
    svc = ContextMemoryService(store)
    svc.save_episodic_run(
        "csm_1",
        EpisodicBriefRecord(
            run_id="run_austin",
            role="Software Engineer",
            location="Austin, TX",
            country_code="us",
            currency="USD",
            pay_period="annual",
            relevant_postings=180,
            median_salary=150_000.0,
            disclosed_share_pct=22.0,
            top_skills=["Python", "Java", "AI"],
            hiring_outlook="Competitive",
        ),
    )
    # Query uses synonym shorthand ("SWE, Dallas") — must still recall Austin Software Engineer!
    recalled = svc.recall_relevant_runs("csm_1", "SWE, Dallas", limit=3)
    assert len(recalled) == 1
    assert recalled[0].run_id == "run_austin"

    delta = compute_historical_delta(
        current_role="Backend Engineer",
        current_location="Dallas, TX",
        current_relevant=210,
        current_median=165_000.0,
        current_currency="USD",
        current_skills=["Python", "Go", "AI"],
        past_runs=recalled,
    )
    assert delta is not None
    assert delta["volume_delta"] == 30
    assert delta["median_salary_delta_pct"] == 10.0
    assert delta["shared_top_skills"] == ["AI", "Python"]
    assert delta["new_top_skills"] == ["Go"]
    close_memory_store(store)


def test_memory_queue_fifo_and_clear_token():
    q = memory_queue_reducer([], [make_memory_event("preference", {"preferred_currency": "USD"}, "n1")])
    q = memory_queue_reducer(q, [make_memory_event("disambiguation", {"term": "eng", "value": "SWE"}, "n2")])
    assert len(q) == 2
    assert q[0]["kind"] == "preference"
    assert q[1]["kind"] == "disambiguation"
    cleared = memory_queue_reducer(q, [CLEAR_TOKEN])
    assert cleared == []


def test_total_llm_outage_never_crashes_and_completes_with_hitl(tmp_path):
    """Even if every single LLM provider is down, ambiguous HITL -> plan -> fetch -> brief succeeds!"""
    postings = _make_fake_postings(25, role="Software Engineer", location="Austin, TX", currency="USD")
    captured_args: list[dict[str, Any]] = []

    @tool(response_format="content_and_artifact")
    def mock_adzuna(
        query: str, location: str = "", country_code: str = "us", page: int = 1, max_days_old: int = 30
    ) -> tuple[str, dict[str, Any]]:
        """Mock tool that records plan-enforced arguments."""
        captured_args.append({"query": query, "country_code": country_code, "max_days_old": max_days_old, "page": page})
        batch = postings if page == 1 else []
        return json.dumps({"status": "ok", "returned_count": len(batch)}), {
            "provider": "adzuna",
            "postings": batch,
            "warning": None,
        }

    settings = Settings(_env_file=None, data_dir=tmp_path, batch_size=25)
    svc = ScoutService(settings=settings, llm_router=TotalOutageLLMRouter(), tools=[mock_adzuna], use_memory_backends=False)

    # 1. Ambiguous request -> rule-based intake STILL triggers Pause #1 cleanly!
    r1 = svc.start_run("Engineer, Texas", user_id="outage_user", require_plan_approval=True)
    assert r1["status"] == "paused"
    assert r1["interrupt"]["pause_type"] == "clarification"
    assert len(r1["context_chain"]) >= 2

    # 2. Resume Pause #1 -> pauses at Pause #2; Store must NOT have any commits yet (queue only!)
    r2 = svc.resume_run(
        r1["thread_id"],
        {"answers": {"role_specialization": "Software Engineer", "location_scope": "Austin, TX"}},
    )
    assert r2["status"] == "paused"
    assert r2["interrupt"]["pause_type"] == "plan_approval"
    assert len(r2["memory_queue"]) >= 1  # Queued disambiguation waiting for terminal commit
    assert svc.memory.get_disambiguations("outage_user") == {}  # Not written mid-run!

    # 3. Approve plan with custom date_range_days=45 -> must be enforced into tool args!
    r3 = svc.resume_run(
        r1["thread_id"],
        {"approved": True, "edited_plan": {"date_range_days": 45, "target_currency": "GBP"}},
    )
    assert r3["status"] == "completed"
    assert captured_args[0]["max_days_old"] == 45
    assert r3["memory_queue"] == []  # Queue drained cleanly at save_memory!
    assert len(r3["memory_commits"]) >= 3
    # Now committed durably to Store:
    assert svc.memory.get_preferences("outage_user").preferred_currency == "GBP"
    assert "engineer" in svc.memory.get_disambiguations("outage_user")
    # Every fallback node logged transparently:
    assert len(r3["market_brief"]["run_notes"]["llm_fallbacks"]) >= 4


def test_plan_date_window_enforced_even_when_llm_passes_wrong_max_days_old(tmp_path):
    """If the LLM ignores the approved plan's date_range_days, jobs_tool_node enforces it."""
    recorded: list[dict[str, Any]] = []
    postings = _make_fake_postings(20, role="Data Analyst", location="Bangalore", currency="INR")

    @tool(response_format="content_and_artifact")
    def spy_tool(query: str, location: str = "", country_code: str = "in", max_days_old: int = 30) -> tuple[str, dict[str, Any]]:
        """Spy jobs tool recording enforced arguments."""
        recorded.append({"country_code": country_code, "max_days_old": max_days_old})
        return json.dumps({"status": "ok", "returned_count": len(postings)}), {
            "provider": "adzuna",
            "postings": postings,
            "warning": None,
        }

    class WrongWindowRouter(FakeLLMRouter):
        def invoke_with_tools(self, tools, messages) -> ToolCallResult:
            if any(getattr(m, "type", "") == "tool" for m in messages):
                return ToolCallResult(message=AIMessage(content="Done"), model_used="gemini:test")
            return ToolCallResult(
                message=AIMessage(
                    content="",
                    tool_calls=[{
                        "name": tools[0].name,
                        "args": {"query": "Data Analyst", "location": "Bangalore", "country_code": "us", "max_days_old": 7},
                        "id": "call_wrong_window",
                        "type": "tool_call",
                    }],
                ),
                model_used="gemini:test",
            )

    settings = Settings(_env_file=None, data_dir=tmp_path, batch_size=20)
    router = WrongWindowRouter(ambiguous=False, role="Data Analyst", location="Bangalore", currency="INR")
    svc = ScoutService(settings=settings, llm_router=router, tools=[spy_tool], use_memory_backends=True)

    r1 = svc.start_run("Data Analyst, Bangalore", require_plan_approval=True)
    r2 = svc.resume_run(r1["thread_id"], {"approved": True, "edited_plan": {"date_range_days": 60}})
    assert r2["status"] == "completed"
    # Tool received enforced country_code='in' and max_days_old=60 instead of LLM's 'us'/7!
    assert recorded[0] == {"country_code": "in", "max_days_old": 60}


def test_skills_insight_count_matches_mentioned_skill_not_total_postings(tmp_path):
    """When Skills insight leads with a specific skill, postings_count must equal that skill's real count."""
    postings = _make_fake_postings(30, role="Data Analyst", location="Bangalore", currency="INR")
    # Give only 7 postings SQL in batch extractions to test count alignment
    class PartialSkillRouter(FakeLLMRouter):
        def invoke_structured(self, schema, messages, tier="fast"):
            res = super().invoke_structured(schema, messages, tier=tier)
            if schema.__name__ == "BatchLLMOutput":
                for idx, ext in enumerate(res.data.extractions):
                    ext.skills = ["SQL", "Python"] if idx < 7 else ["Excel"]
            return res

    @tool(response_format="content_and_artifact")
    def mock_jobs(query: str, location: str = "", page: int = 1) -> tuple[str, dict[str, Any]]:
        """Mock jobs tool."""
        batch = postings if page == 1 else []
        return json.dumps({"status": "ok", "returned_count": len(batch)}), {
            "provider": "mock", "postings": batch, "warning": None
        }

    settings = Settings(_env_file=None, data_dir=tmp_path, batch_size=30)
    svc = ScoutService(settings=settings, llm_router=PartialSkillRouter(), tools=[mock_jobs], use_memory_backends=True)
    res = svc.start_run("Data Analyst, Bangalore", require_plan_approval=False)
    assert res["status"] == "completed"

    skills_insight = next(i for i in res["market_brief"]["insights"] if i["dimension"] == "Skills")
    # FakeLLMRouter's Skills insight leads with "SQL..." -> count must be aligned to SQL's real count (7), NOT 30!
    assert skills_insight["postings_count"] == 7
    assert len(skills_insight["sample_posting_ids"]) == 6  # capped at 6 sample IDs from SQL's 7 postings
