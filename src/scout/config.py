"""Application settings loaded from environment variables and .env."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_data_dir() -> Path:
    # Vercel serverless filesystems are read-only outside /tmp
    if os.environ.get("VERCEL"):
        return Path("/tmp/scout_data")
    return Path("./data")


class Settings(BaseSettings):
    """Typed runtime configuration for Talent Market Scout."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM providers (Primary: Google Gemini, Automatic Fallback: Anthropic Claude)
    gemini_api_key: str | None = Field(default=None, alias="GEMINI_API_KEY")
    google_api_key: str | None = Field(default=None, alias="GOOGLE_API_KEY")
    anthropic_api_key: str | None = Field(default=None, alias="ANTHROPIC_API_KEY")

    primary_llm_model: str = Field(default="gemini-2.5-flash", alias="PRIMARY_LLM_MODEL")
    primary_synthesis_model: str = Field(
        default="gemini-2.5-flash", alias="PRIMARY_SYNTHESIS_MODEL"
    )
    secondary_gemini_model: str = Field(
        default="gemini-3.8-flash", alias="SECONDARY_GEMINI_MODEL"
    )
    fallback_llm_model: str = Field(
        default="claude-haiku-4-5-20251001", alias="FALLBACK_LLM_MODEL"
    )
    fallback_synthesis_model: str = Field(
        default="claude-sonnet-4-6", alias="FALLBACK_SYNTHESIS_MODEL"
    )

    # Jobs APIs
    adzuna_app_id: str | None = Field(default=None, alias="ADZUNA_APP_ID")
    adzuna_app_key: str | None = Field(default=None, alias="ADZUNA_APP_KEY")
    rapidapi_key: str | None = Field(default=None, alias="RAPIDAPI_KEY")

    @field_validator(
        "gemini_api_key",
        "google_api_key",
        "anthropic_api_key",
        "adzuna_app_id",
        "adzuna_app_key",
        "rapidapi_key",
        mode="before",
    )
    @classmethod
    def _strip_secret_whitespace(cls, v: str | None) -> str | None:
        if isinstance(v, str):
            cleaned = v.strip()
            return cleaned or None
        return v

    # Storage & caching
    data_dir: Path = Field(default_factory=_default_data_dir, alias="DATA_DIR")
    enable_api_cache: bool = Field(default=True, alias="ENABLE_API_CACHE")
    api_cache_ttl_hours: int = Field(default=168, alias="API_CACHE_TTL_HOURS")

    # Agent execution & batching guardrails
    batch_size: int = Field(default=30, alias="BATCH_SIZE", ge=5, le=100)
    max_concurrency: int = Field(default=3, alias="MAX_CONCURRENCY", ge=1, le=20)
    min_relevant_postings: int = Field(default=15, alias="MIN_RELEVANT_POSTINGS", ge=1)
    max_search_retries: int = Field(default=2, alias="MAX_SEARCH_RETRIES", ge=0, le=2)
    max_tool_calls_per_attempt: int = Field(
        default=6, alias="MAX_TOOL_CALLS_PER_ATTEMPT", ge=1, le=15
    )
    http_timeout_seconds: float = Field(default=20.0, alias="HTTP_TIMEOUT_SECONDS")

    @property
    def resolved_gemini_key(self) -> str | None:
        return self.gemini_api_key or self.google_api_key

    @property
    def has_adzuna(self) -> bool:
        return bool(self.adzuna_app_id and self.adzuna_app_key)

    @property
    def has_jsearch(self) -> bool:
        return bool(self.rapidapi_key)

    @property
    def checkpoint_db_path(self) -> Path:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        return self.data_dir / "checkpoints.sqlite"

    @property
    def memory_db_path(self) -> Path:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        return self.data_dir / "memory_store.sqlite"

    @property
    def cache_db_path(self) -> Path:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        return self.data_dir / "api_cache.sqlite"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime Settings instance."""
    return Settings()
