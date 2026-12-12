"""Tests for multi-currency, multi-period, LPA, and predicted-salary normalization."""

from scout.analytics.metrics import compute_market_metrics, exact_percentile
from scout.analytics.salary import format_money, normalize_posting_salary, parse_salary_from_text


def test_parse_indian_lpa_and_inr():
    parsed = parse_salary_from_text("Compensation: 8 - 12 LPA + bonus", default_currency="INR")
    assert parsed is not None
    lo, hi, cur, per = parsed
    assert cur == "INR"
    assert per == "annual"
    assert lo == 800_000.0
    assert hi == 1_200_000.0


def test_hourly_to_annual_normalization():
    posting = {
        "posting_id": "P001",
        "country_code": "us",
        "salary_min": 65.0,
        "salary_max": 75.0,
        "salary_currency": "USD",
        "salary_period": "hourly",
        "salary_is_predicted": False,
        "description": "",
    }
    norm = normalize_posting_salary(posting, target_currency="USD", target_period="annual")
    assert norm is not None
    assert norm.is_disclosed is True
    assert norm.period == "annual"
    assert norm.period_converted is True
    assert norm.min_val == 65.0 * 2080
    assert norm.max_val == 75.0 * 2080
    assert norm.midpoint == 70.0 * 2080


def test_annual_to_hourly_and_text_extraction():
    posting = {
        "posting_id": "P002",
        "country_code": "us",
        "salary_min": None,
        "salary_max": None,
        "salary_is_predicted": False,
        "description": "Competitive base salary $104,000 - $124,800 per year plus equity.",
    }
    norm = normalize_posting_salary(posting, target_currency="USD", target_period="hourly")
    assert norm is not None
    assert norm.is_disclosed is True
    assert norm.extraction_source == "text"
    assert norm.min_val == 50.0
    assert norm.max_val == 60.0


def test_adzuna_predicted_salary_excluded_from_disclosed_rate():
    postings = [
        {
            "posting_id": "P001",
            "source": "adzuna",
            "title": "Data Analyst",
            "company": "Acme",
            "location": "Austin, TX",
            "country_code": "us",
            "url": "https://example.com/1",
            "salary_min": 90_000.0,
            "salary_max": 110_000.0,
            "salary_currency": "USD",
            "salary_period": "annual",
            "salary_is_predicted": False,
            "description": "SQL Python",
        },
        {
            "posting_id": "P002",
            "source": "adzuna",
            "title": "Data Analyst",
            "company": "Beta",
            "location": "Austin, TX",
            "country_code": "us",
            "url": "https://example.com/2",
            "salary_min": 85_000.0,
            "salary_max": 95_000.0,
            "salary_currency": "USD",
            "salary_period": "annual",
            "salary_is_predicted": True,  # Adzuna estimate — NOT employer-disclosed!
            "description": "SQL Tableau",
        },
    ]
    metrics = compute_market_metrics(
        deduped_postings=postings,
        batch_results=[],
        total_fetched=2,
        duplicates_removed=0,
        target_currency="USD",
        target_period="annual",
    )
    assert metrics.compensation.disclosed_count == 1
    assert metrics.compensation.disclosed_share_pct == 50.0
    assert metrics.compensation.predicted_only_count == 1
    assert metrics.compensation.median == 100_000.0
    assert metrics.compensation.predicted_median == 90_000.0
    assert metrics.compensation_confidence == "Low"
    assert metrics.unique_employers_count == 2
    assert len(metrics.compensation.salary_buckets) == 1
    assert metrics.compensation.salary_buckets[0]["count"] == 1


def test_spam_salary_outlier_rejected_and_zero_disclosure_graceful():
    posting = {
        "posting_id": "P001",
        "source": "adzuna",
        "title": "Engineer",
        "company": "SpamCo",
        "location": "Texas",
        "country_code": "us",
        "url": "",
        "salary_min": 1.0,
        "salary_max": 5.0,
        "salary_currency": "USD",
        "salary_period": "annual",
        "salary_is_predicted": False,
        "description": "No pay listed.",
    }
    assert normalize_posting_salary(posting, "USD", "annual") is None

    metrics = compute_market_metrics(
        deduped_postings=[posting],
        batch_results=[],
        total_fetched=1,
        duplicates_removed=0,
        target_currency="USD",
        target_period="annual",
    )
    assert metrics.compensation.disclosed_count == 0
    assert metrics.compensation.median is None
    assert metrics.compensation.confidence_tag == "Low"


def test_exact_percentiles_and_formatting():
    vals = [80_000.0, 90_000.0, 100_000.0, 110_000.0, 120_000.0]
    assert exact_percentile(vals, 0.25) == 90_000.0
    assert exact_percentile(vals, 0.50) == 100_000.0
    assert exact_percentile(vals, 0.75) == 110_000.0
    assert "LPA" in format_money(1_200_000.0, "INR", "annual")
    assert "$100,000/yr" == format_money(100_000.0, "USD", "annual")
