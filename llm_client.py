"""LLM client abstraction for Part D.

The default transport is the assignment-supplied ``mock_llm.post`` function.
Live OpenAI-compatible requests are opt-in and only use environment variables.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Iterable

BASE_DELAY = 0.05
MODEL = "openai/gpt-4o-mini"
LIVE_URL = os.getenv(
    "LLM_API_URL",
    os.getenv("OPENROUTER_API_URL", "https://openrouter.ai/api/v1/chat/completions"),
)
RATE_LIMIT_RECOVERIES = 0
LAST_FINISH_NOTE = ""

try:
    import mock_llm as _mock_llm
except ModuleNotFoundError:
    _mock_llm = None


def reset_metrics() -> None:
    """Reset call/recovery metrics maintained by this module."""
    global RATE_LIMIT_RECOVERIES, LAST_FINISH_NOTE
    RATE_LIMIT_RECOVERIES = 0
    LAST_FINISH_NOTE = ""


def mock_available() -> bool:
    """Return whether the user-supplied mock_llm.py module is importable."""
    return _mock_llm is not None


def require_mock() -> None:
    """Raise a clear error for workflows that need the unavailable mock."""
    if not mock_available():
        raise RuntimeError(
            "mock_llm.py is required but absent. Add the user-supplied "
            "mock_llm.py without modification before running LLM calls."
        )


def reset_mock() -> None:
    """Reset the supplied mock, using its documented reset API if present."""
    require_mock()
    reset = getattr(_mock_llm, "reset", None)
    if callable(reset):
        reset()
        return
    for name in ("reset_mock", "reset_state"):
        reset = getattr(_mock_llm, name, None)
        if callable(reset):
            reset()
            return


def _response_parts(response: object) -> tuple[int, dict]:
    if hasattr(response, "status_code"):
        status = int(response.status_code)
        payload = response.json()
    elif isinstance(response, dict):
        status = int(response.get("status_code", response.get("status", 200)))
        payload = response.get("json", response)
    else:
        raise RuntimeError(f"Unexpected LLM response type: {type(response).__name__}")
    if not isinstance(payload, dict):
        raise RuntimeError("LLM response JSON must be an object.")
    return status, payload


def _extract_content(payload: dict) -> tuple[str, str]:
    try:
        choice = payload["choices"][0]
        message = choice["message"]
        content = message.get("content", "")
        finish_reason = choice.get("finish_reason") or ""
    except (KeyError, IndexError, TypeError):
        raise RuntimeError("LLM response did not contain choices[0].message.content.")
    if not isinstance(content, str):
        content = str(content)
    note = ""
    if finish_reason == "length":
        note = "NOTICE: finish_reason=length; output may be truncated."
        print(note, file=sys.stderr)
    return content, note


def call_llm(
    messages: Iterable[dict],
    temperature: float = 0.0,
    max_tokens: int = 300,
) -> str:
    """Call the mock (or opt-in live OpenRouter endpoint) and return text only.

    Retries HTTP 429 at most three times with BASE_DELAY * 2**n seconds.
    Successful recovery from 429 increments RATE_LIMIT_RECOVERIES. HTTP 400,
    401, and 404 raise clear errors. A length finish reason prints a note and
    is also available as LAST_FINISH_NOTE; it never changes response text.
    """
    global RATE_LIMIT_RECOVERIES, LAST_FINISH_NOTE
    LAST_FINISH_NOTE = ""
    normalized_messages = list(messages)
    payload = {
        "model": MODEL,
        "messages": normalized_messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    live = os.getenv("LLM_MODE", "mock").strip().lower() == "live"
    if live:
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError(
                "LLM_MODE=live requires OPENROUTER_API_KEY in the environment."
            )
        import requests

        headers = {
            "Authorization": "Bearer " + api_key,
            "Content-Type": "application/json",
        }
    else:
        require_mock()
        headers = {
            "Authorization": "Bearer mock-token",
            "Content-Type": "application/json",
        }

    for retry_number in range(4):
        if live:
            response = requests.post(LIVE_URL, headers=headers, json=payload, timeout=60)
        else:
            response = _mock_llm.post(
                _mock_llm.URL,
                headers=headers,
                json=payload,
            )

        status, response_payload = _response_parts(response)
        if status == 200:
            content, note = _extract_content(response_payload)
            LAST_FINISH_NOTE = note
            if retry_number > 0:
                RATE_LIMIT_RECOVERIES += 1
            return content
        if status == 429 and retry_number < 3:
            time.sleep(BASE_DELAY * (2 ** retry_number))
            continue
        if status == 400:
            raise RuntimeError(f"LLM HTTP 400: bad request - {response_payload}")
        if status == 401:
            raise RuntimeError("LLM HTTP 401: unauthorized; check the API key.")
        if status == 404:
            raise RuntimeError("LLM HTTP 404: endpoint or model not found.")
        if status == 429:
            raise RuntimeError("LLM HTTP 429: rate limit; retries exhausted.")
        raise RuntimeError(f"LLM HTTP {status}: {response_payload}")
