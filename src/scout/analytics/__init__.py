"""Deterministic analytics engine for traceable talent market intelligence."""

from scout.analytics.dedupe import deduplicate_postings
from scout.analytics.metrics import compute_market_metrics
from scout.analytics.salary import NormalizedSalary, format_money, normalize_posting_salary
from scout.analytics.skills import canonicalize_and_count_skills, normalize_skill_name

__all__ = [
    "NormalizedSalary",
    "canonicalize_and_count_skills",
    "compute_market_metrics",
    "deduplicate_postings",
    "format_money",
    "normalize_posting_salary",
    "normalize_skill_name",
]
