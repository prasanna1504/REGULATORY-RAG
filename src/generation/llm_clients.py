"""Unified interface for OpenAI / Anthropic / Google LLMs.

Design note (see DESIGN.md §"Cache-friendly prompts"):

Prompt caching is a first-class feature of this module. The ``system`` argument
to every ``generate()`` call is assumed to be *stable* across requests (static
rules, citation format, refusal pattern) and is marked cacheable where the
provider supports it explicitly:

  - Anthropic: wraps ``system`` in a single text block with
    ``cache_control={"type": "ephemeral"}``. Docs:
    https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching
  - OpenAI:    cache hits happen automatically for prefixes >= 1024 tokens.
    Docs: https://platform.openai.com/docs/guides/prompt-caching
  - Google:    explicit context caching has a separate API; for the per-call
    path here, we rely on the provider's internal optimisations.

The returned ``LLMResult.usage`` includes ``cached_tokens`` when the provider
reports it, so the eval harness can quantify cache hit rate.

Usage:
    client = get_client("openai:gpt-4o-mini")
    result = client.generate(system="...", user="...")
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential

load_dotenv()


@dataclass
class LLMResult:
    text: str
    model: str
    # usage keys: prompt_tokens, completion_tokens, total_tokens,
    #            cached_tokens (reported by OpenAI / Anthropic when available),
    #            cache_creation_tokens (Anthropic only)
    usage: dict[str, int] = field(default_factory=dict)
    latency_ms: int = 0
    raw: Any = None


class BaseLLMClient:
    provider: str = "base"

    def __init__(self, model: str):
        self.model = model

    def generate(
        self,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResult:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# OpenAI
# ---------------------------------------------------------------------------
class OpenAIClient(BaseLLMClient):
    provider = "openai"

    def __init__(self, model: str):
        super().__init__(model)
        from openai import OpenAI  # noqa: WPS433
        self._client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=30), reraise=True)
    def generate(self, system, user, temperature=0.0, max_tokens=1024) -> LLMResult:
        t0 = time.perf_counter()
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        latency = int((time.perf_counter() - t0) * 1000)

        u = resp.usage
        # OpenAI returns prompt_tokens_details.cached_tokens when caching hits.
        details = getattr(u, "prompt_tokens_details", None)
        cached = getattr(details, "cached_tokens", 0) if details is not None else 0

        return LLMResult(
            text=resp.choices[0].message.content or "",
            model=self.model,
            usage={
                "prompt_tokens": getattr(u, "prompt_tokens", 0),
                "completion_tokens": getattr(u, "completion_tokens", 0),
                "total_tokens": getattr(u, "total_tokens", 0),
                "cached_tokens": int(cached or 0),
            },
            latency_ms=latency,
            raw=resp,
        )


# ---------------------------------------------------------------------------
# Anthropic
# ---------------------------------------------------------------------------
class AnthropicClient(BaseLLMClient):
    provider = "anthropic"

    def __init__(self, model: str):
        super().__init__(model)
        from anthropic import Anthropic  # noqa: WPS433
        self._client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=30), reraise=True)
    def generate(self, system, user, temperature=0.0, max_tokens=1024) -> LLMResult:
        t0 = time.perf_counter()
        # Marking the system prompt as an ephemeral cache block lets Anthropic
        # reuse it across requests within the cache TTL (~5 min). This is the
        # single biggest cost/latency win for a stable-prefix RAG workload.
        resp = self._client.messages.create(
            model=self.model,
            system=[
                {
                    "type": "text",
                    "text": system,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[{"role": "user", "content": user}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        latency = int((time.perf_counter() - t0) * 1000)

        u = resp.usage
        return LLMResult(
            text="".join(b.text for b in resp.content if getattr(b, "type", "") == "text"),
            model=self.model,
            usage={
                "prompt_tokens": u.input_tokens,
                "completion_tokens": u.output_tokens,
                "total_tokens": u.input_tokens + u.output_tokens,
                "cached_tokens": getattr(u, "cache_read_input_tokens", 0) or 0,
                "cache_creation_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0,
            },
            latency_ms=latency,
            raw=resp,
        )


# ---------------------------------------------------------------------------
# Google Gemini  (uses google-genai >= 1.0 / v1 endpoint)
# ---------------------------------------------------------------------------
class GoogleClient(BaseLLMClient):
    provider = "google"

    def __init__(self, model: str):
        super().__init__(model)
        from google import genai  # noqa: WPS433
        self._client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=30), reraise=True)
    def generate(self, system, user, temperature=0.0, max_tokens=1024) -> LLMResult:
        from google.genai import types  # noqa: WPS433
        t0 = time.perf_counter()
        resp = self._client.models.generate_content(
            model=self.model,
            contents=user,
            config=types.GenerateContentConfig(
                system_instruction=system,
                temperature=temperature,
                max_output_tokens=max_tokens,
            ),
        )
        latency = int((time.perf_counter() - t0) * 1000)
        meta = getattr(resp, "usage_metadata", None)

        return LLMResult(
            text=resp.text if hasattr(resp, "text") else "",
            model=self.model,
            usage={
                "prompt_tokens": getattr(meta, "prompt_token_count", 0) or 0,
                "completion_tokens": getattr(meta, "candidates_token_count", 0) or 0,
                "total_tokens": getattr(meta, "total_token_count", 0) or 0,
                "cached_tokens": getattr(meta, "cached_content_token_count", 0) or 0,
            },
            latency_ms=latency,
            raw=resp,
        )


# ---------------------------------------------------------------------------
# Groq
# ---------------------------------------------------------------------------
class GroqClient(BaseLLMClient):
    provider = "groq"

    def __init__(self, model: str):
        super().__init__(model)
        from groq import Groq  # noqa: WPS433
        self._client = Groq(api_key=os.getenv("GROQ_API_KEY"))

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=30), reraise=True)
    def generate(self, system, user, temperature=0.0, max_tokens=1024) -> LLMResult:
        t0 = time.perf_counter()
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        latency = int((time.perf_counter() - t0) * 1000)
        u = resp.usage

        return LLMResult(
            text=resp.choices[0].message.content or "",
            model=self.model,
            usage={
                "prompt_tokens": getattr(u, "prompt_tokens", 0),
                "completion_tokens": getattr(u, "completion_tokens", 0),
                "total_tokens": getattr(u, "total_tokens", 0),
            },
            latency_ms=latency,
            raw=resp,
        )


# ---------------------------------------------------------------------------
# Mock (for testing/benchmarking retrieval only)
# ---------------------------------------------------------------------------
class MockClient(BaseLLMClient):
    provider = "mock"

    def generate(self, system, user, temperature=0.0, max_tokens=1024) -> LLMResult:
        return LLMResult(
            text="[MOCK ANSWER] Retrieval-only mode. Provide API keys for real generation.",
            model=self.model,
            usage={"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
            latency_ms=10,
        )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
_CLIENT_REGISTRY: dict[str, type[BaseLLMClient]] = {
    "openai": OpenAIClient,
    "anthropic": AnthropicClient,
    "google": GoogleClient,
    "groq": GroqClient,
    "mock": MockClient,
}


def get_client(model_id: str) -> BaseLLMClient:
    if ":" not in model_id:
        raise ValueError(
            f"Model id must be 'provider:model_name' (e.g. 'openai:gpt-4o-mini'); got {model_id!r}"
        )
    provider, model = model_id.split(":", 1)
    try:
        cls = _CLIENT_REGISTRY[provider]
    except KeyError as err:
        raise ValueError(f"Unknown provider {provider!r}; expected one of {list(_CLIENT_REGISTRY)}") from err
    return cls(model)
