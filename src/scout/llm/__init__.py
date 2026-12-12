"""LLM routing with structured-output retries and automatic Gemini -> Claude fallback."""

from scout.llm.client import LLMRouter, StructuredCallResult, ToolCallResult

__all__ = ["LLMRouter", "StructuredCallResult", "ToolCallResult"]
