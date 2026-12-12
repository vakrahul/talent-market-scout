"""Real public Jobs API LangChain @tools bound to the agent model.

Each tool uses LangChain's `response_format="content_and_artifact"`:
  - `content`: compact JSON summary (counts, sample titles, pagination hint, warnings)
               so the tool-calling LLM decides next calls without context overflow.
  - `artifact`: full list of normalized JobPosting dicts ingested into ScoutState.

Providers:
  1. `search_adzuna_jobs`   — Primary recommended API (16+ countries incl. US & India,
                              supports salary_is_predicted distinction & pagination).
  2. `search_jsearch_jobs`  — Optional RapidAPI JSearch (broad US/India + structured pay).
  3. `search_remotive_jobs` — Free public no-key API for remote tech/data/engineering jobs.
  4. `search_muse_jobs`     — Free public no-key API for US & global enterprise jobs.
"""

from __future__ import annotations

import json
import logging
import random
import re
import time
from datetime import datetime, timezone
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import httpx
from langchain_core.tools import BaseTool, tool

from scout.config import get_settings
from scout.tools.cache import PersistentHTTPCache, RateLimiter

logger = logging.getLogger(__name__)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")

COUNTRY_CURRENCY_MAP: dict[str, str] = {
    "us": "USD",
    "in": "INR",
    "gb": "GBP",
    "uk": "GBP",
    "ca": "CAD",
    "au": "AUD",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "at": "EUR",
    "be": "EUR",
    "it": "EUR",
    "es": "EUR",
    "sg": "SGD",
    "nz": "NZD",
    "ch": "CHF",
    "pl": "PLN",
    "br": "BRL",
    "mx": "MXN",
    "za": "ZAR",
}

ADZUNA_SUPPORTED_COUNTRIES = {
    "at", "au", "be", "br", "ca", "ch", "de", "es", "fr",
    "gb", "in", "it", "mx", "nl", "nz", "pl", "sg", "us", "za",
}

_rate_limiter = RateLimiter(min_interval_seconds=0.7)
_cache_singleton: PersistentHTTPCache | None = None


def get_http_cache() -> PersistentHTTPCache:
    global _cache_singleton
    if _cache_singleton is None:
        settings = get_settings()
        _cache_singleton = PersistentHTTPCache(
            db_path=settings.cache_db_path,
            ttl_hours=settings.api_cache_ttl_hours,
            enabled=settings.enable_api_cache,
        )
    return _cache_singleton


def reset_http_cache(cache: PersistentHTTPCache | None = None) -> None:
    """Allow tests to inject an isolated cache instance."""
    global _cache_singleton
    _cache_singleton = cache


def _clean_text(text: str | None, max_len: int = 1600) -> str:
    if not text:
        return ""
    stripped = _HTML_TAG_RE.sub(" ", text)
    compact = _WHITESPACE_RE.sub(" ", stripped).strip()
    return compact[:max_len]


def _sanitize_job_url(url: str | None) -> str:
    """Strip API tracking/credential query params (such as Adzuna's utm_source=app_id)."""
    if not url:
        return ""
    try:
        parsed = urlparse(url.strip())
        blocked = {"utm_source", "utm_medium", "app_id", "app_key", "api_key"}
        kept = [(k, v) for k, v in parse_qsl(parsed.query) if k.lower() not in blocked]
        return urlunparse(parsed._replace(query=urlencode(kept)))
    except Exception:
        return str(url).strip()


def _compute_age_days(iso_date: str | None) -> int | None:
    if not iso_date:
        return None
    try:
        cleaned = iso_date.replace("Z", "+00:00")
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = datetime.now(timezone.utc) - dt
        return max(0, delta.days)
    except Exception:
        return None


def _http_get_with_retry(
    provider: str,
    url: str,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    max_retries: int = 3,
) -> tuple[dict[str, Any] | None, str | None]:
    """GET JSON with strict timeout, rate limiting, and exponential backoff on 429/5xx."""
    settings = get_settings()
    last_err: str | None = None

    for attempt in range(1, max_retries + 1):
        _rate_limiter.wait(provider)
        try:
            with httpx.Client(timeout=settings.http_timeout_seconds, follow_redirects=True) as client:
                resp = client.get(url, params=params, headers=headers)
            if resp.status_code == 200:
                return resp.json(), None
            if resp.status_code == 429:
                retry_after = resp.headers.get("Retry-After")
                delay = float(retry_after) if (retry_after and retry_after.isdigit()) else (1.5 * attempt + random.uniform(0.2, 0.8))
                last_err = f"{provider} rate-limited (HTTP 429)"
                logger.warning("%s — retrying in %.1fs (%d/%d)", last_err, delay, attempt, max_retries)
                if attempt < max_retries:
                    time.sleep(min(delay, 6.0))
                    continue
                return None, last_err
            if resp.status_code in (500, 502, 503, 504):
                last_err = f"{provider} server error (HTTP {resp.status_code})"
                if attempt < max_retries:
                    time.sleep(1.0 * attempt)
                    continue
                return None, last_err
            # Non-retryable 4xx (e.g. quota exceeded, invalid auth, unsupported country)
            body_snippet = resp.text[:220].replace("\n", " ")
            return None, f"{provider} HTTP {resp.status_code}: {body_snippet}"
        except httpx.TimeoutException:
            last_err = f"{provider} request timed out after {settings.http_timeout_seconds}s"
            if attempt < max_retries:
                time.sleep(1.0 * attempt)
                continue
        except Exception as exc:
            last_err = f"{provider} request error: {type(exc).__name__}: {str(exc)[:180]}"
            if attempt < max_retries:
                time.sleep(0.8 * attempt)
                continue

    return None, last_err


def _summarize_tool_result(
    provider: str,
    postings: list[dict[str, Any]],
    total_available: int | None = None,
    page: int = 1,
    cached: bool = False,
    warning: str | None = None,
) -> tuple[str, dict[str, Any]]:
    disclosed = sum(
        1
        for p in postings
        if (p.get("salary_min") or p.get("salary_max")) and not p.get("salary_is_predicted")
    )
    sample_titles = [
        f"{p.get('title', '?')} @ {p.get('company', '?')} ({p.get('location', '?')})"
        for p in postings[:5]
    ]
    summary = {
        "status": "ok" if postings else ("error" if warning else "empty"),
        "provider": provider,
        "page": page,
        "returned_count": len(postings),
        "total_available": total_available,
        "disclosed_salary_count": disclosed,
        "cached": cached,
        "sample_postings": sample_titles,
        "warning": warning,
    }
    artifact = {
        "provider": provider,
        "postings": postings,
        "warning": warning,
        "cached": cached,
    }
    return json.dumps(summary, ensure_ascii=False), artifact


@tool(response_format="content_and_artifact")
def search_adzuna_jobs(
    query: str,
    location: str = "",
    country_code: str = "us",
    page: int = 1,
    results_per_page: int = 50,
    max_days_old: int = 30,
) -> tuple[str, dict[str, Any]]:
    """Search real active job postings from the Adzuna Jobs API.

    Use this as the primary jobs tool for US ('us'), India ('in'), UK ('gb'), Canada ('ca'),
    Germany ('de'), Australia ('au'), Singapore ('sg'), and other supported countries.
    Prefer results_per_page=50 to gather rich samples in fewer API calls.
    Increment page (1, 2, 3...) to paginate when more postings are needed.
    """
    settings = get_settings()
    if not settings.has_adzuna:
        return _summarize_tool_result(
            provider="adzuna",
            postings=[],
            page=page,
            warning="Adzuna API credentials (ADZUNA_APP_ID / ADZUNA_APP_KEY) are not configured.",
        )

    cc = (country_code or "us").strip().lower()
    if cc == "uk":
        cc = "gb"
    if cc not in ADZUNA_SUPPORTED_COUNTRIES:
        return _summarize_tool_result(
            provider="adzuna",
            postings=[],
            page=page,
            warning=f"Adzuna does not support country_code='{cc}'. Try search_remotive_jobs or search_muse_jobs.",
        )

    page = max(1, min(int(page), 10))
    results_per_page = max(10, min(int(results_per_page), 50))
    max_days_old = max(7, min(int(max_days_old), 180))

    cache_params = {
        "country_code": cc,
        "page": page,
        "what": query.strip().lower(),
        "where": (location or "").strip().lower(),
        "results_per_page": results_per_page,
        "max_days_old": max_days_old,
    }

    cache = get_http_cache()
    raw_payload = cache.get("adzuna", cache_params)
    cached = raw_payload is not None
    warning: str | None = None

    if raw_payload is None:
        url = f"https://api.adzuna.com/v1/api/jobs/{cc}/search/{page}"
        params: dict[str, Any] = {
            "app_id": settings.adzuna_app_id,
            "app_key": settings.adzuna_app_key,
            "results_per_page": results_per_page,
            "what": query.strip(),
            "max_days_old": max_days_old,
            "content-type": "application/json",
        }
        loc_clean = (location or "").strip()
        if loc_clean and loc_clean.lower() not in ("remote", "anywhere", "any", "worldwide", "us", "usa", "india", "uk"):
            params["where"] = loc_clean

        raw_payload, warning = _http_get_with_retry("adzuna", url, params=params)
        if raw_payload is not None:
            cache.set("adzuna", cache_params, raw_payload)

    if raw_payload is None:
        return _summarize_tool_result(
            provider="adzuna",
            postings=[],
            page=page,
            cached=False,
            warning=warning or "Adzuna returned no data.",
        )

    default_currency = COUNTRY_CURRENCY_MAP.get(cc, "USD")
    postings: list[dict[str, Any]] = []
    for item in raw_payload.get("results", []):
        sal_min = item.get("salary_min")
        sal_max = item.get("salary_max")
        is_pred = str(item.get("salary_is_predicted", "0")).strip().lower() in ("1", "true")
        created = item.get("created")
        company_obj = item.get("company") or {}
        location_obj = item.get("location") or {}
        loc_display = location_obj.get("display_name") or location or cc.upper()

        postings.append(
            {
                "posting_id": "",
                "source": "adzuna",
                "source_id": str(item.get("id", "")),
                "title": _clean_text(item.get("title"), max_len=160) or "Untitled Role",
                "company": _clean_text(company_obj.get("display_name"), max_len=120) or "Undisclosed Employer",
                "location": _clean_text(loc_display, max_len=120),
                "country_code": cc,
                "url": _sanitize_job_url(item.get("redirect_url")),
                "posted_at": created,
                "age_days": _compute_age_days(created),
                "description": _clean_text(item.get("description"), max_len=1600),
                "salary_min": float(sal_min) if sal_min is not None else None,
                "salary_max": float(sal_max) if sal_max is not None else None,
                "salary_currency": default_currency if (sal_min is not None or sal_max is not None) else None,
                "salary_period": "annual" if (sal_min is not None or sal_max is not None) else None,
                "salary_is_predicted": is_pred,
                "raw_salary_text": None,
                "work_mode_hint": item.get("contract_time") or None,
                "query_used": f"adzuna:{cc}:{query}@{location}:p{page}",
            }
        )

    return _summarize_tool_result(
        provider="adzuna",
        postings=postings,
        total_available=raw_payload.get("count"),
        page=page,
        cached=cached,
        warning=warning,
    )


@tool(response_format="content_and_artifact")
def search_jsearch_jobs(
    query: str,
    location: str = "",
    country_code: str = "us",
    page: int = 1,
    date_posted: str = "month",
) -> tuple[str, dict[str, Any]]:
    """Search real active job postings via RapidAPI JSearch (Google Jobs aggregator).

    Only available when RAPIDAPI_KEY is configured. Useful across US, India, and global locations.
    date_posted accepts: 'all', 'today', '3days', 'week', 'month'.
    """
    settings = get_settings()
    if not settings.has_jsearch:
        return _summarize_tool_result(
            provider="jsearch",
            postings=[],
            page=page,
            warning="RAPIDAPI_KEY is not configured; skipping JSearch.",
        )

    full_query = f"{query.strip()} in {location.strip()}" if location.strip() else query.strip()
    cc = (country_code or "us").strip().lower()[:2]
    page = max(1, min(int(page), 5))
    cache_params = {
        "query": full_query.lower(),
        "country": cc,
        "page": page,
        "date_posted": date_posted,
    }

    cache = get_http_cache()
    raw_payload = cache.get("jsearch", cache_params)
    cached = raw_payload is not None
    warning: str | None = None

    if raw_payload is None:
        url = "https://jsearch.p.rapidapi.com/search"
        headers = {
            "x-rapidapi-key": settings.rapidapi_key or "",
            "x-rapidapi-host": "jsearch.p.rapidapi.com",
        }
        params = {
            "query": full_query,
            "page": str(page),
            "num_pages": "1",
            "country": cc,
            "date_posted": date_posted if date_posted in ("all", "today", "3days", "week", "month") else "month",
        }
        raw_payload, warning = _http_get_with_retry("jsearch", url, params=params, headers=headers)
        if raw_payload is not None:
            cache.set("jsearch", cache_params, raw_payload)

    if raw_payload is None:
        return _summarize_tool_result(
            provider="jsearch",
            postings=[],
            page=page,
            warning=warning or "JSearch returned no data.",
        )

    postings: list[dict[str, Any]] = []
    for item in raw_payload.get("data", []):
        city = item.get("job_city") or ""
        state = item.get("job_state") or ""
        country = item.get("job_country") or cc.upper()
        loc_parts = [p for p in (city, state, country) if p]
        posted_at = item.get("job_posted_at_datetime_utc")
        period_raw = (item.get("job_salary_period") or "").lower()
        period_map = {"year": "annual", "annual": "annual", "month": "monthly", "hour": "hourly", "day": "daily"}
        sal_min = item.get("job_min_salary")
        sal_max = item.get("job_max_salary")

        postings.append(
            {
                "posting_id": "",
                "source": "jsearch",
                "source_id": str(item.get("job_id", "")),
                "title": _clean_text(item.get("job_title"), max_len=160) or "Untitled Role",
                "company": _clean_text(item.get("employer_name"), max_len=120) or "Undisclosed Employer",
                "location": ", ".join(loc_parts) or location or country,
                "country_code": cc,
                "url": str(item.get("job_apply_link") or item.get("job_google_link") or ""),
                "posted_at": posted_at,
                "age_days": _compute_age_days(posted_at),
                "description": _clean_text(item.get("job_description"), max_len=1600),
                "salary_min": float(sal_min) if sal_min is not None else None,
                "salary_max": float(sal_max) if sal_max is not None else None,
                "salary_currency": item.get("job_salary_currency") or COUNTRY_CURRENCY_MAP.get(cc, "USD"),
                "salary_period": period_map.get(period_raw, "annual") if (sal_min or sal_max) else None,
                "salary_is_predicted": False,
                "raw_salary_text": item.get("job_salary"),
                "work_mode_hint": "remote" if item.get("job_is_remote") else None,
                "query_used": f"jsearch:{full_query}:p{page}",
            }
        )

    return _summarize_tool_result(
        provider="jsearch",
        postings=postings,
        total_available=len(postings),
        page=page,
        cached=cached,
        warning=warning,
    )


@tool(response_format="content_and_artifact")
def search_remotive_jobs(
    query: str,
    limit: int = 50,
) -> tuple[str, dict[str, Any]]:
    """Search public remote job postings from the free Remotive API (no API key required).

    Best used as a secondary source for remote-friendly tech, data, engineering, or product roles,
    or as a resilient fallback if primary jobs APIs are rate-limited.
    """
    limit = max(10, min(int(limit), 100))
    cache_params = {"search": query.strip().lower(), "limit": limit}
    cache = get_http_cache()
    raw_payload = cache.get("remotive", cache_params)
    cached = raw_payload is not None
    warning: str | None = None

    if raw_payload is None:
        url = "https://remotive.com/api/remote-jobs"
        params = {"search": query.strip(), "limit": limit}
        raw_payload, warning = _http_get_with_retry("remotive", url, params=params)
        if raw_payload is not None:
            cache.set("remotive", cache_params, raw_payload)

    if raw_payload is None:
        return _summarize_tool_result(
            provider="remotive",
            postings=[],
            warning=warning or "Remotive returned no data.",
        )

    postings: list[dict[str, Any]] = []
    for item in raw_payload.get("jobs", [])[:limit]:
        pub_date = item.get("publication_date")
        raw_sal = (item.get("salary") or "").strip() or None
        postings.append(
            {
                "posting_id": "",
                "source": "remotive",
                "source_id": str(item.get("id", "")),
                "title": _clean_text(item.get("title"), max_len=160) or "Untitled Role",
                "company": _clean_text(item.get("company_name"), max_len=120) or "Undisclosed Employer",
                "location": _clean_text(item.get("candidate_required_location") or "Remote", max_len=120),
                "country_code": "us",
                "url": str(item.get("url") or ""),
                "posted_at": pub_date,
                "age_days": _compute_age_days(pub_date),
                "description": _clean_text(item.get("description"), max_len=1600),
                "salary_min": None,
                "salary_max": None,
                "salary_currency": None,
                "salary_period": None,
                "salary_is_predicted": False,
                "raw_salary_text": raw_sal,
                "work_mode_hint": "remote",
                "query_used": f"remotive:{query}",
            }
        )

    return _summarize_tool_result(
        provider="remotive",
        postings=postings,
        total_available=raw_payload.get("job-count") or len(postings),
        cached=cached,
        warning=warning,
    )


@tool(response_format="content_and_artifact")
def search_muse_jobs(
    query: str,
    location: str = "",
    page: int = 1,
) -> tuple[str, dict[str, Any]]:
    """Search public job postings from The Muse API (no API key required).

    Best used as a secondary/fallback source for US or global roles. Note: The Muse filters by
    location/category and returns up to 20 postings per page; we filter titles locally for query relevance.
    """
    page = max(1, min(int(page), 5))
    cache_params = {"query": query.strip().lower(), "location": (location or "").strip().lower(), "page": page}
    cache = get_http_cache()
    raw_payload = cache.get("muse", cache_params)
    cached = raw_payload is not None
    warning: str | None = None

    if raw_payload is None:
        url = "https://www.themuse.com/api/public/jobs"
        params: dict[str, Any] = {"page": page}
        if location.strip() and location.strip().lower() not in ("any", "anywhere"):
            params["location"] = location.strip()
        raw_payload, warning = _http_get_with_retry("muse", url, params=params)
        if raw_payload is not None:
            cache.set("muse", cache_params, raw_payload)

    if raw_payload is None:
        return _summarize_tool_result(
            provider="muse",
            postings=[],
            page=page,
            warning=warning or "The Muse returned no data.",
        )

    query_tokens = {t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) > 2}
    postings: list[dict[str, Any]] = []
    for item in raw_payload.get("results", []):
        title = _clean_text(item.get("name"), max_len=160)
        desc = _clean_text(item.get("contents"), max_len=1600)
        haystack = f"{title} {desc[:400]}".lower()
        if query_tokens and not any(tok in haystack for tok in query_tokens):
            continue
        locs = [loc.get("name", "") for loc in (item.get("locations") or []) if loc.get("name")]
        comp = (item.get("company") or {}).get("name") or "Undisclosed Employer"
        pub_date = item.get("publication_date")
        url_link = (item.get("refs") or {}).get("landing_page") or ""

        postings.append(
            {
                "posting_id": "",
                "source": "muse",
                "source_id": str(item.get("id", "")),
                "title": title or "Untitled Role",
                "company": _clean_text(comp, max_len=120),
                "location": ", ".join(locs[:2]) or location or "Unspecified",
                "country_code": "us",
                "url": url_link,
                "posted_at": pub_date,
                "age_days": _compute_age_days(pub_date),
                "description": desc,
                "salary_min": None,
                "salary_max": None,
                "salary_currency": None,
                "salary_period": None,
                "salary_is_predicted": False,
                "raw_salary_text": None,
                "work_mode_hint": "remote" if any("remote" in loc.lower() or "flexible" in loc.lower() for loc in locs) else None,
                "query_used": f"muse:{query}@{location}:p{page}",
            }
        )

    return _summarize_tool_result(
        provider="muse",
        postings=postings,
        total_available=raw_payload.get("total"),
        page=page,
        cached=cached,
        warning=warning,
    )


def get_available_jobs_tools() -> list[BaseTool]:
    """Return the active list of LangChain @tool jobs APIs based on configured credentials."""
    settings = get_settings()
    tools: list[BaseTool] = []
    if settings.has_adzuna:
        tools.append(search_adzuna_jobs)
    if settings.has_jsearch:
        tools.append(search_jsearch_jobs)
    tools.extend([search_remotive_jobs, search_muse_jobs])
    return tools
