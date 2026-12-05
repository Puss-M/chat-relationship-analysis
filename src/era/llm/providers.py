"""Stdlib-only LLM providers.

Two thin adapters are provided:

* :class:`OpenAICompatibleClient` — any server speaking the
  ``/chat/completions`` shape (OpenAI, vLLM, Ollama, LM Studio, ...).
* :class:`AnthropicClient` — the ``/v1/messages`` API.

Both use :mod:`urllib.request` only, so the project carries no vendor SDK. No
API key is ever hardcoded or logged; keys arrive from the caller or from
:func:`from_env`, and the graceful default when nothing is configured is
``None`` (the layer then leaves the deterministic assessment untouched).
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from era.llm.base import LLMClient, LLMError

__all__ = [
    "AnthropicClient",
    "OpenAICompatibleClient",
    "from_env",
]

_DEFAULT_OPENAI_BASE = "https://api.openai.com/v1"
_DEFAULT_ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
_ANTHROPIC_VERSION = "2023-06-01"


def _post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    *,
    timeout: float,
) -> dict[str, Any]:
    """POST ``payload`` as JSON and return the decoded response object.

    Uses only the standard library. Any transport or HTTP error is normalised
    into :class:`LLMError` so callers never see urllib exceptions. Error bodies
    are truncated and the API key is never included.
    """
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers=headers,
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
        except Exception:  # pragma: no cover - defensive
            detail = ""
        raise LLMError(f"HTTP {exc.code} from LLM endpoint: {detail}") from exc
    except urllib.error.URLError as exc:
        raise LLMError(f"could not reach LLM endpoint: {exc.reason}") from exc
    except TimeoutError as exc:
        raise LLMError("LLM request timed out") from exc

    try:
        decoded = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise LLMError(f"LLM endpoint returned non-JSON: {raw[:200]!r}") from exc
    if not isinstance(decoded, dict):
        raise LLMError("LLM endpoint returned a non-object JSON payload")
    return decoded


@dataclass
class OpenAICompatibleClient:
    """Client for any OpenAI-style ``/chat/completions`` server."""

    api_key: str
    base_url: str = _DEFAULT_OPENAI_BASE
    model: str = "gpt-4o-mini"
    timeout: float = 30.0
    _headers_extra: dict[str, str] = field(default_factory=dict, repr=False)

    def complete(self, *, system: str, user: str, max_tokens: int = 1200) -> str:
        url = f"{self.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            **self._headers_extra,
        }
        payload = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        data = _post_json(url, payload, headers, timeout=self.timeout)
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"unexpected OpenAI response shape: {str(data)[:200]}") from exc


@dataclass
class AnthropicClient:
    """Client for the Anthropic ``/v1/messages`` API."""

    api_key: str
    model: str = "claude-3-5-sonnet-latest"
    timeout: float = 30.0

    def complete(self, *, system: str, user: str, max_tokens: int = 1200) -> str:
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": _ANTHROPIC_VERSION,
        }
        payload = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        data = _post_json(_DEFAULT_ANTHROPIC_URL, payload, headers, timeout=self.timeout)
        try:
            return data["content"][0]["text"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"unexpected Anthropic response shape: {str(data)[:200]}") from exc


def from_env() -> LLMClient | None:
    """Build a client from ``ERA_LLM_*`` environment variables, or ``None``.

    Recognised variables:

    * ``ERA_LLM_PROVIDER`` — ``openai`` or ``anthropic`` (case-insensitive).
    * ``ERA_LLM_API_KEY`` — required; absence returns ``None``.
    * ``ERA_LLM_BASE_URL`` — OpenAI-compatible base URL override.
    * ``ERA_LLM_MODEL`` — model id override.

    Returning ``None`` when unconfigured is the documented graceful-degradation
    path: callers pass the result straight into ``enrich_assessment``'s
    ``client`` argument and the deterministic assessment flows through untouched.
    """
    provider = (os.environ.get("ERA_LLM_PROVIDER") or "").strip().lower()
    api_key = os.environ.get("ERA_LLM_API_KEY") or ""
    if not provider or not api_key:
        return None

    base_url = os.environ.get("ERA_LLM_BASE_URL") or ""
    model = os.environ.get("ERA_LLM_MODEL") or ""

    if provider == "openai":
        kwargs: dict[str, Any] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        if model:
            kwargs["model"] = model
        return OpenAICompatibleClient(**kwargs)
    if provider == "anthropic":
        kwargs = {"api_key": api_key}
        if model:
            kwargs["model"] = model
        return AnthropicClient(**kwargs)
    return None
