"""Minimal client for Groq's OpenAI-compatible chat API, with retries and usage accounting."""

import logging
import time
from dataclasses import dataclass
from typing import Any

import httpx

from core.settings import get_settings

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
MAX_ATTEMPTS = 5
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
# Waits above this are not transient (e.g. a daily token limit): fail fast instead of sleeping.
MAX_RETRY_WAIT_SECONDS = 90.0

logger = logging.getLogger(__name__)


class RateLimitWaitTooLongError(RuntimeError):
    """The provider asked us to wait longer than MAX_RETRY_WAIT_SECONDS."""


@dataclass(frozen=True)
class ChatResponse:
    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_seconds: float
    raw_message: dict[str, Any]


class GroqChatClient:
    def __init__(self, api_key: str, timeout_seconds: float = 120.0):
        if not api_key:
            raise ValueError("GROQ_API_KEY is not set (see .env.example)")
        self._http_client = httpx.Client(
            base_url=GROQ_BASE_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout_seconds,
        )

    def __enter__(self) -> "GroqChatClient":
        return self

    def __exit__(self, *exception_info: object) -> None:
        self._http_client.close()

    def complete(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_completion_tokens: int = 2048,
        **extra_parameters: Any,
    ) -> ChatResponse:
        request_body = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_completion_tokens": max_completion_tokens,
            **extra_parameters,
        }

        for attempt_number in range(1, MAX_ATTEMPTS + 1):
            request_start_time = time.monotonic()
            try:
                http_response = self._http_client.post("/chat/completions", json=request_body)
            except httpx.TransportError:
                if attempt_number == MAX_ATTEMPTS:
                    raise
                logger.warning(
                    "Network error; retrying (attempt %d/%d)", attempt_number, MAX_ATTEMPTS
                )
                time.sleep(2**attempt_number)
                continue

            if (
                http_response.status_code in RETRYABLE_STATUS_CODES
                and attempt_number < MAX_ATTEMPTS
            ):
                wait_seconds = _retry_delay_seconds(http_response, attempt_number)
                if wait_seconds > MAX_RETRY_WAIT_SECONDS:
                    raise RateLimitWaitTooLongError(
                        f"Groq returned {http_response.status_code} and asked to wait "
                        f"{wait_seconds:.0f}s (likely a daily token limit for {model}). "
                        f"Details: {http_response.text[:300]}"
                    )
                logger.warning(
                    "Groq %d for %s: waiting %.0fs (attempt %d/%d)",
                    http_response.status_code,
                    model,
                    wait_seconds,
                    attempt_number,
                    MAX_ATTEMPTS,
                )
                time.sleep(wait_seconds)
                continue
            if http_response.is_error:
                raise RuntimeError(
                    f"Groq API error {http_response.status_code}: {http_response.text[:500]}"
                )

            response_body = http_response.json()
            response_message = response_body["choices"][0]["message"]
            token_usage = response_body.get("usage", {})
            return ChatResponse(
                text=(response_message.get("content") or "").strip(),
                model=response_body.get("model", model),
                prompt_tokens=token_usage.get("prompt_tokens", 0),
                completion_tokens=token_usage.get("completion_tokens", 0),
                latency_seconds=time.monotonic() - request_start_time,
                raw_message=response_message,
            )

        raise RuntimeError(f"Groq request failed after {MAX_ATTEMPTS} attempts")


def _retry_delay_seconds(http_response: httpx.Response, attempt_number: int) -> float:
    """Use the server's Retry-After when given; otherwise back off exponentially."""
    retry_after_header = http_response.headers.get("retry-after")
    if retry_after_header:
        try:
            return float(retry_after_header)
        except ValueError:
            pass
    return float(2**attempt_number)


def get_chat_client() -> GroqChatClient:
    return GroqChatClient(api_key=get_settings().groq_api_key)
