"""Tests for the 3-Tier Context Memory Layer built on LangGraph's official SqliteStore."""

from scout.memory.store import ContextMemoryService, close_memory_store, create_memory_store
from scout.models.schemas import EpisodicBriefRecord


def test_three_tier_memory_persists_across_sqlite_store_restart(tmp_path):
    db_file = tmp_path / "memory.sqlite"

    # Session 1: write across all 3 user-choice tiers using official LangGraph SqliteStore
    store1 = create_memory_store(db_file)
    svc1 = ContextMemoryService(store1)

    svc1.update_preferences("csm_rahul", {"preferred_currency": "INR", "preferred_work_mode": "hybrid"})
    svc1.save_episodic_run(
        "csm_rahul",
        EpisodicBriefRecord(
            run_id="run_001",
            role="Data Analyst",
            location="Bangalore",
            country_code="in",
            currency="INR",
            pay_period="annual",
            relevant_postings=48,
            median_salary=1_100_000.0,
            disclosed_share_pct=42.0,
            top_skills=["SQL", "Python", "Power BI"],
            hiring_outlook="Competitive",
        ),
    )
    svc1.save_disambiguation("csm_rahul", "engineer", "Software Engineer", field="role")
    svc1.save_disambiguation("csm_rahul", "engineer", "Software Engineer", field="role")
    close_memory_store(store1)

    # Session 2: reopen from SQLite on disk — verify full durability with built-in SqliteStore
    store2 = create_memory_store(db_file)
    svc2 = ContextMemoryService(store2)

    ctx = svc2.hydrate_context("csm_rahul", "Senior Data Analyst in Bangalore")
    assert ctx.preferences.preferred_currency == "INR"
    assert ctx.preferences.preferred_work_mode == "hybrid"
    assert len(ctx.relevant_past_runs) == 1
    assert ctx.relevant_past_runs[0].role == "Data Analyst"
    assert ctx.disambiguations["engineer"].resolved_value == "Software Engineer"
    assert ctx.disambiguations["engineer"].confirmed_count == 2

    # Verify individual disambiguation deletion and clean full reset
    svc2.delete_disambiguation("csm_rahul", "engineer")
    assert svc2.get_disambiguations("csm_rahul") == {}

    svc2.clear_user_memory("csm_rahul")
    assert svc2.get_preferences("csm_rahul").preferred_currency is None
    assert svc2.list_runs("csm_rahul") == []
    close_memory_store(store2)
