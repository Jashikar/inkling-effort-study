"""OpenRouter boundary. Everything provider-specific lives here.

The runner only sees two outcomes besides success:
  TransientError: no usable answer came back (rate limit, 5xx, network, timeout,
                  empty body). Safe to retry.
  PermanentError: the request itself is wrong (400, 401, 402 out of credit, 404).
                  Retrying won't help, so the run stops.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from openai import APIConnectionError, APIStatusError, OpenAI

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
RETRYABLE_STATUS = {408, 409, 425, 429}


class TransientError(Exception):
    """A failure where retrying the same request is safe and may succeed."""


class PermanentError(Exception):
    """A failure that retrying cannot fix. The runner stops on these."""


@dataclass
class ModelSettings:
    """Request settings that must be identical across every effort level."""

    model: str
    temperature: float
    max_tokens: int
    timeout_s: float
    provider_order: list[str] = field(default_factory=list)
    allow_fallbacks: bool = False

    def request_meta(self, effort: str) -> dict[str, Any]:
        """Return what gets logged with every attempt as the 'request' field."""
        return {
            "model": self.model,
            "effort": effort,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "provider_order": list(self.provider_order),
            "allow_fallbacks": self.allow_fallbacks,
        }


class OpenRouterClient:
    """Thin wrapper: send one chat request, return the full response as a dict."""

    def __init__(self, api_key: str, settings: ModelSettings) -> None:
        self.settings = settings
        # max_retries=0: the runner does all retrying, so every attempt gets logged.
        self._client = OpenAI(
            base_url=OPENROUTER_BASE_URL,
            api_key=api_key,
            timeout=settings.timeout_s,
            max_retries=0,
        )

    def call(self, messages: list[dict[str, str]], effort: str) -> dict[str, Any]:
        """Send one request. Raise TransientError or PermanentError on failure."""
        extra_body: dict[str, Any] = {
            "reasoning": {"effort": effort},
            "usage": {"include": True},  # ask OpenRouter to report the real cost
        }
        if self.settings.provider_order:
            extra_body["provider"] = {
                "order": self.settings.provider_order,
                "allow_fallbacks": self.settings.allow_fallbacks,
            }
        try:
            response = self._client.chat.completions.create(
                model=self.settings.model,
                messages=messages,
                temperature=self.settings.temperature,
                max_tokens=self.settings.max_tokens,
                extra_body=extra_body,
            )
        except APIConnectionError as exc:  # includes timeouts
            raise TransientError(f"{type(exc).__name__}: {exc}") from exc
        except APIStatusError as exc:
            message = f"HTTP {exc.status_code}: {exc.message}"
            if exc.status_code in RETRYABLE_STATUS or exc.status_code >= 500:
                raise TransientError(message) from exc
            raise PermanentError(message) from exc

        data = response.model_dump()
        check_response_has_answer(data)
        return data


def check_response_has_answer(data: dict[str, Any]) -> None:
    """Raise TransientError when a 200 response carries no usable choice.

    OpenRouter can return HTTP 200 with an error object instead of an answer
    (for example, the upstream provider failed mid-generation).
    """
    if data.get("error"):
        raise TransientError(f"error in 200 body: {data['error']}")
    choices = data.get("choices") or []
    if not choices:
        raise TransientError("response had no choices")
    if choices[0].get("error"):
        raise TransientError(f"error in choice: {choices[0]['error']}")
