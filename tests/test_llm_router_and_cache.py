"""Tests for LLMRouter retry/fallback failover, PersistentHTTPCache, and tool error envelopes."""

from __future__ import annotations

import json

from pydantic import BaseModel

from scout.config import Settings
from scout.llm.client import LLMRouter
from scout.tools.cache import PersistentHTTPCache
from scout.tools.jobs_api import search_adzuna_jobs


class DummySchema(BaseModel):
    answer: str


class _BrokenRunnable:
    def __init__(self, mode: str = "raise") -> None:
        self.mode = mode
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        if self.mode == "none":
            return None
        raise RuntimeError("Simulated primary LLM rate limit / malformed JSON")


class _HealthyRunnable:
    def __init__(self, answer: str = "fallback-ok") -> None:
        self.answer = answer
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        return DummySchema(answer=self.answer)


class _StubModel:
    def __init__(self, runnable) -> None:
        self._runnable = runnable

    def with_structured_output(self, schema):
        return self._runnable


def test_llm_router_retries_and_falls_back_on_malformed_or_failed_primary(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    broken = _BrokenRunnable(mode="none")
    broken_secondary = _BrokenRunnable(mode="raise")
    healthy = _HealthyRunnable(answer="claude-rescued")

    router = LLMRouter(
        settings=Settings(_env_file=None),
        primary_fast=_StubModel(broken),
        secondary_gemini=_StubModel(broken_secondary),
        fallback_fast=_StubModel(healthy),
        max_attempts_per_provider=2,
    )
    res = router.invoke_structured(DummySchema, [("human", "test")], tier="fast")
    assert broken.calls == 2  # Retried twice on primary before failing over
    assert broken_secondary.calls == 2  # Retried twice on secondary before failing over to Claude
    assert healthy.calls == 1
    assert res.data.answer == "claude-rescued"
    assert res.fallback_triggered is True
    assert res.fallback_reason is not None


def test_persistent_http_cache_roundtrip(tmp_path):
    cache = PersistentHTTPCache(tmp_path / "cache.sqlite", ttl_hours=24, enabled=True)
    params = {"query": "data analyst", "location": "bangalore", "page": 1}
    assert cache.get("adzuna", params) is None
    cache.set("adzuna", params, {"count": 42, "results": []})
    hit = cache.get("adzuna", params)
    assert hit is not None
    assert hit["count"] == 42


def test_adzuna_tool_handles_unsupported_country_gracefully():
    content, artifact = search_adzuna_jobs.func(
        query="Data Analyst", location="Mars", country_code="zz", page=1
    )
    parsed = json.loads(content)
    assert parsed["status"] == "error"
    assert artifact["postings"] == []
    assert "does not support" in (artifact["warning"] or "")
