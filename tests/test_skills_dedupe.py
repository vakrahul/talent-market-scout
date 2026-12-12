"""Tests for posting deduplication and canonical once-per-posting skill counting."""

from scout.analytics.dedupe import deduplicate_postings
from scout.analytics.skills import canonicalize_and_count_skills


def test_deduplication_prefers_richer_record_and_assigns_ids():
    raw = [
        {
            "source": "adzuna",
            "source_id": "101",
            "title": "Senior Data Analyst",
            "company": "Acme Inc.",
            "location": "Bangalore, Karnataka",
            "url": "https://adzuna.in/land/ad/101?se=abc",
            "salary_min": None,
            "salary_max": None,
            "salary_is_predicted": False,
            "description": "Short desc",
        },
        # Same URL with different tracking query param AND disclosed salary -> should win!
        {
            "source": "adzuna",
            "source_id": "999",
            "title": "Senior Data Analyst",
            "company": "Acme Technologies Pvt Ltd",
            "location": "Bangalore",
            "url": "https://adzuna.in/land/ad/101?se=xyz",
            "salary_min": 1_200_000.0,
            "salary_max": 1_600_000.0,
            "salary_is_predicted": False,
            "description": "Detailed job description with SQL and Python",
        },
        # Cross-source duplicate by normalized (title, company, city)
        {
            "source": "muse",
            "source_id": "m-5",
            "title": "Senior Data Analyst",
            "company": "Acme",
            "location": "Bangalore, India",
            "url": "https://themuse.com/jobs/acme/1",
            "salary_min": None,
            "salary_max": None,
            "salary_is_predicted": False,
            "description": "Short",
        },
        # Distinct posting
        {
            "source": "adzuna",
            "source_id": "202",
            "title": "Business Intelligence Analyst",
            "company": "Zeta Corp",
            "location": "Bangalore",
            "url": "https://adzuna.in/land/ad/202",
            "description": "Power BI and SQL",
        },
    ]

    deduped, removed = deduplicate_postings(raw)
    assert len(deduped) == 2
    assert removed == 2
    assert [p["posting_id"] for p in deduped] == ["P001", "P002"]
    assert deduped[0]["salary_min"] == 1_200_000.0


def test_skill_canonicalization_merges_variants_and_counts_once_per_posting():
    posting_skills = {
        # Posting P001 mentions three Postgres variants — must only count ONCE for P001!
        "P001": ["Postgres", "PostgreSQL", "PSQL", "PowerBI", "MS Excel"],
        "P002": ["postgresql", "Power BI", "K8s", "Looker Studio"],
        "P003": ["Python", "PySpark", "Apache Spark", "CustomDB"],
    }

    top_skills, per_posting = canonicalize_and_count_skills(
        posting_skills=posting_skills,
        total_relevant_postings=3,
        learned_aliases={"customdb": "CustomDB"},
        llm_aliases={"looker studio": "Looker"},
    )

    counts = {s.canonical_skill: s for s in top_skills}
    assert counts["PostgreSQL"].count == 2  # P001 + P002 (NOT 4!)
    assert set(counts["PostgreSQL"].sample_posting_ids) == {"P001", "P002"}
    assert "Postgres" in counts["PostgreSQL"].merged_variants
    assert counts["Power BI"].count == 2
    assert counts["Apache Spark"].count == 1  # PySpark + Apache Spark merged once in P003!
    assert counts["Kubernetes"].count == 1
    assert counts["Looker"].count == 1
    assert per_posting["P001"].count("PostgreSQL") == 1


def test_skill_canonicalization_prevents_circular_alias_flip():
    """Even if an LLM suggests `ai -> Artificial Intelligence`, canonical `AI` stays cycle-free."""
    posting_skills = {
        "P001": ["AI", "Artificial Intelligence"],
        "P002": ["artificial intelligence"],
    }
    top_skills, _ = canonicalize_and_count_skills(
        posting_skills=posting_skills,
        total_relevant_postings=2,
        llm_aliases={"ai": "Artificial Intelligence", "ai tools": "Artificial Intelligence"},
    )
    counts = {s.canonical_skill: s.count for s in top_skills}
    assert counts["AI"] == 2
    assert "Artificial Intelligence" not in counts

