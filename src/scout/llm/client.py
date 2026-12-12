"""Resilient LLM router: Google Gemini primary + Anthropic Claude automatic fallback.

Handles:
  - Strict Pydantic structured output via `.with_structured_output()`
  - Automatic retries on transient errors or malformed structured output
  - Seamless cross-provider failover (Gemini -> Claude) with full Run Notes tracking
  - Tool-calling bindings with the same automatic failover guarantees
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Sequence, TypeVar

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel

from scout.config import Settings, get_settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_RETRY_DELAY_RE = re.compile(r"retry\s+in\s+(\d+(?:\.\d+)?)s|retryDelay['\":\s]+(\d+)s", re.IGNORECASE)


def _extract_retry_delay(exc: Exception) -> float | None:
    msg = str(exc)
    if "429" not in msg and "RESOURCE_EXHAUSTED" not in msg:
        return None
    m = _RETRY_DELAY_RE.search(msg)
    if m:
        val = float(m.group(1) or m.group(2))
        return min(val + 1.0, 35.0)
    return 15.0


def _is_auth_or_not_found(exc: Exception) -> bool:
    msg = str(exc)
    return any(tok in msg for tok in ("401", "403", "404", "invalid x-api-key", "NOT_FOUND"))


@dataclass
class StructuredCallResult:
    """Envelope returned by structured LLM calls with full provenance."""

    data: Any
    model_used: str
    fallback_triggered: bool = False
    fallback_reason: str | None = None


@dataclass
class ToolCallResult:
    """Envelope returned by tool-bound LLM calls."""

    message: AIMessage
    model_used: str
    fallback_triggered: bool = False
    fallback_reason: str | None = None


class LLMRouter:
    """Manages primary (Gemini) and fallback (Claude) chat models with retries."""

    def __init__(
        self,
        settings: Settings | None = None,
        primary_fast: Any | None = None,
        primary_synthesis: Any | None = None,
        secondary_gemini: Any | None = None,
        fallback_fast: Any | None = None,
        fallback_synthesis: Any | None = None,
        max_attempts_per_provider: int = 2,
    ) -> None:
        self.settings = settings or get_settings()
        self.max_attempts_per_provider = max_attempts_per_provider
        self._primary_fast = primary_fast
        self._primary_synthesis = primary_synthesis
        self._secondary_gemini = secondary_gemini
        self._fallback_fast = fallback_fast
        self._fallback_synthesis = fallback_synthesis

    def _build_gemini(self, model_name: str, temperature: float | None = None) -> Any | None:
        api_key = self.settings.resolved_gemini_key
        if not api_key:
            return None
        from langchain_google_genai import ChatGoogleGenerativeAI

        kwargs: dict[str, Any] = {
            "model": model_name,
            "google_api_key": api_key,
            "max_retries": 1,
            "timeout": 60,
        }
        # Avoid fixed-default sampling warnings on Gemini 2.5+ / 3.x models
        if temperature is not None and not model_name.startswith(("gemini-2.5", "gemini-3")):
            kwargs["temperature"] = temperature
        return ChatGoogleGenerativeAI(**kwargs)

    def _build_claude(self, model_name: str, temperature: float = 0.0) -> Any | None:
        api_key = self.settings.anthropic_api_key
        if not api_key:
            return None
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=model_name,
            api_key=api_key,
            temperature=temperature,
            max_retries=1,
            timeout=60,
        )

    def _get_models(self, tier: str = "fast") -> list[tuple[str, Any, bool]]:
        """Return ordered failover chain: Primary Gemini -> Secondary Gemini -> Fallback Claude."""
        models: list[tuple[str, Any, bool]] = []
        if tier == "synthesis":
            if self._primary_synthesis is None:
                self._primary_synthesis = self._build_gemini(self.settings.primary_synthesis_model)
            if self._secondary_gemini is None and self.settings.secondary_gemini_model != self.settings.primary_synthesis_model:
                self._secondary_gemini = self._build_gemini(self.settings.secondary_gemini_model)
            if self._fallback_synthesis is None:
                self._fallback_synthesis = self._build_claude(
                    self.settings.fallback_synthesis_model, temperature=0.15
                )
            if self._primary_synthesis is not None:
                models.append((f"gemini:{self.settings.primary_synthesis_model}", self._primary_synthesis, False))
            if self._secondary_gemini is not None:
                models.append((f"gemini:{self.settings.secondary_gemini_model}", self._secondary_gemini, True))
            if self._fallback_synthesis is not None:
                models.append((f"claude:{self.settings.fallback_synthesis_model}", self._fallback_synthesis, True))
        else:
            if self._primary_fast is None:
                self._primary_fast = self._build_gemini(self.settings.primary_llm_model)
            if self._secondary_gemini is None and self.settings.secondary_gemini_model != self.settings.primary_llm_model:
                self._secondary_gemini = self._build_gemini(self.settings.secondary_gemini_model)
            if self._fallback_fast is None:
                self._fallback_fast = self._build_claude(
                    self.settings.fallback_llm_model, temperature=0.0
                )
            if self._primary_fast is not None:
                models.append((f"gemini:{self.settings.primary_llm_model}", self._primary_fast, False))
            if self._secondary_gemini is not None:
                models.append((f"gemini:{self.settings.secondary_gemini_model}", self._secondary_gemini, True))
            if self._fallback_fast is not None:
                models.append((f"claude:{self.settings.fallback_llm_model}", self._fallback_fast, True))

        if not models:
            raise RuntimeError(
                "No LLM provider configured. Set GEMINI_API_KEY and/or ANTHROPIC_API_KEY in .env."
            )
        return models

    def invoke_structured(
        self,
        schema: type[T],
        messages: Sequence[BaseMessage | tuple[str, str]],
        tier: str = "fast",
    ) -> StructuredCallResult:
        """Synchronously invoke structured output with retries, 429 pacing, and automatic fallback."""
        candidates = self._get_models(tier=tier)
        last_error: Exception | None = None
        primary_failure_reason: str | None = None
        rate_limit_delay: float | None = None

        for round_idx in range(2):
            for label, model, is_fallback in candidates:
                structured_runnable = model.with_structured_output(schema)
                for attempt in range(1, self.max_attempts_per_provider + 1):
                    try:
                        result = structured_runnable.invoke(messages)
                        if result is None:
                            raise ValueError(f"{label} returned None for schema {schema.__name__}")
                        validated = (
                            result if isinstance(result, schema) else schema.model_validate(result)
                        )
                        return StructuredCallResult(
                            data=validated,
                            model_used=label,
                            fallback_triggered=is_fallback and primary_failure_reason is not None,
                            fallback_reason=primary_failure_reason if is_fallback else None,
                        )
                    except Exception as exc:
                        last_error = exc
                        logger.warning(
                            "Structured output failed on %s (attempt %d/%d) for %s: %s",
                            label,
                            attempt,
                            self.max_attempts_per_provider,
                            schema.__name__,
                            str(exc)[:220],
                        )
                        if _is_auth_or_not_found(exc):
                            break  # Don't waste retries on invalid key or deprecated model
                        rl = _extract_retry_delay(exc)
                        if rl is not None:
                            rate_limit_delay = rl
                            break  # Fail over immediately to next model with its own quota bucket
                        if attempt < self.max_attempts_per_provider:
                            time.sleep(min(2.0, 0.5 * attempt))
                if not is_fallback and primary_failure_reason is None:
                    primary_failure_reason = (
                        f"{label} failed ({type(last_error).__name__}: {str(last_error)[:160]})"
                    )

            # If we hit 429 across all models in round 0, respect retryDelay once and retry cleanly
            if round_idx == 0 and rate_limit_delay is not None:
                logger.info("Rate limited across models; waiting %.1fs before retry round.", rate_limit_delay)
                time.sleep(rate_limit_delay)
                rate_limit_delay = None
            else:
                break

        raise RuntimeError(
            f"All LLM providers failed for structured schema {schema.__name__}: {last_error}"
        )

    async def ainvoke_structured(
        self,
        schema: type[T],
        messages: Sequence[BaseMessage | tuple[str, str]],
        tier: str = "fast",
    ) -> StructuredCallResult:
        """Asynchronously invoke structured output with retries and automatic fallback."""
        candidates = self._get_models(tier=tier)
        last_error: Exception | None = None
        primary_failure_reason: str | None = None

        for label, model, is_fallback in candidates:
            structured_runnable = model.with_structured_output(schema)
            for attempt in range(1, self.max_attempts_per_provider + 1):
                try:
                    result = await structured_runnable.ainvoke(messages)
                    if result is None:
                        raise ValueError(f"{label} returned None for schema {schema.__name__}")
                    validated = (
                        result if isinstance(result, schema) else schema.model_validate(result)
                    )
                    return StructuredCallResult(
                        data=validated,
                        model_used=label,
                        fallback_triggered=is_fallback and primary_failure_reason is not None,
                        fallback_reason=primary_failure_reason if is_fallback else None,
                    )
                except Exception as exc:
                    last_error = exc
                    logger.warning(
                        "Async structured output failed on %s (attempt %d/%d) for %s: %s",
                        label,
                        attempt,
                        self.max_attempts_per_provider,
                        schema.__name__,
                        exc,
                    )
                    if attempt < self.max_attempts_per_provider:
                        await asyncio.sleep(min(2.0, 0.5 * attempt))
            if not is_fallback:
                primary_failure_reason = f"{label} failed ({type(last_error).__name__}: {str(last_error)[:160]})"

        raise RuntimeError(
            f"All LLM providers failed for structured schema {schema.__name__}: {last_error}"
        )

    def invoke_with_tools(
        self,
        tools: Sequence[BaseTool],
        messages: Sequence[BaseMessage | tuple[str, str]],
    ) -> ToolCallResult:
        """Invoke tool-bound LLM synchronously with 429 pacing and automatic fallback."""
        candidates = self._get_models(tier="fast")
        last_error: Exception | None = None
        primary_failure_reason: str | None = None
        rate_limit_delay: float | None = None

        for round_idx in range(2):
            for label, model, is_fallback in candidates:
                bound = model.bind_tools(list(tools))
                for attempt in range(1, self.max_attempts_per_provider + 1):
                    try:
                        msg = bound.invoke(messages)
                        if not isinstance(msg, AIMessage):
                            msg = AIMessage(content=str(msg))
                        return ToolCallResult(
                            message=msg,
                            model_used=label,
                            fallback_triggered=is_fallback and primary_failure_reason is not None,
                            fallback_reason=primary_failure_reason if is_fallback else None,
                        )
                    except Exception as exc:
                        last_error = exc
                        logger.warning(
                            "Tool-calling failed on %s (attempt %d/%d): %s",
                            label,
                            attempt,
                            self.max_attempts_per_provider,
                            str(exc)[:220],
                        )
                        if _is_auth_or_not_found(exc):
                            break
                        rl = _extract_retry_delay(exc)
                        if rl is not None:
                            rate_limit_delay = rl
                            break
                        if attempt < self.max_attempts_per_provider:
                            time.sleep(min(2.0, 0.5 * attempt))
                if not is_fallback and primary_failure_reason is None:
                    primary_failure_reason = (
                        f"{label} tool call failed ({type(last_error).__name__}: {str(last_error)[:160]})"
                    )

            if round_idx == 0 and rate_limit_delay is not None:
                logger.info("Tool-calling rate limited; waiting %.1fs before retry round.", rate_limit_delay)
                time.sleep(rate_limit_delay)
                rate_limit_delay = None
            else:
                break

        raise RuntimeError(f"All LLM providers failed for tool calling: {last_error}")
