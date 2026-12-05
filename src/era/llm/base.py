"""Provider-agnostic LLM client contract and response parsing.

The LLM layer is deliberately decoupled from any vendor SDK. A client is any
object that implements :class:`LLMClient` — the bundled providers use only the
standard library, and tests use a :class:`~typing.Protocol`-compatible fake.

Everything in this module is pure and network-free, which is what makes the
qualitative layer testable without credentials.
"""

from __future__ import annotations

import json
import re
from typing import Any, Protocol, runtime_checkable

__all__ = [
    "ExtractionParseError",
    "LLMClient",
    "LLMError",
    "extract_json",
]


class LLMError(Exception):
    """Base error for any failure in the LLM layer."""


class ExtractionParseError(LLMError):
    """Raised when a model response does not contain a usable JSON object."""


@runtime_checkable
class LLMClient(Protocol):
    """Minimal structural interface every provider must satisfy.

    Implementations are synchronous and return the raw assistant text. Parsing
    and validation happen in :mod:`era.llm.enrich`, not here.
    """

    def complete(self, *, system: str, user: str, max_tokens: int = 1200) -> str:
        """Return the assistant's completion for a system + user prompt."""
        ...


_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def _load_dict(candidate: str) -> dict[str, Any] | None:
    """Parse ``candidate`` as JSON and return it only if it is an object."""
    candidate = candidate.strip()
    if not candidate:
        return None
    try:
        parsed = json.loads(candidate)
    except (json.JSONDecodeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _balanced_object(text: str, start: int) -> str | None:
    """Return the brace-balanced object beginning at ``start`` (string-aware)."""
    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def extract_json(text: str) -> dict[str, Any]:
    """Pull the first JSON object out of a model response.

    Handles the common failure modes of real models: raw JSON, a ```` ```json ````
    fenced block, and JSON embedded in leading/trailing prose. Nested braces and
    braces inside string literals are respected.

    Raises:
        ExtractionParseError: if no valid top-level JSON object can be found.
    """
    if not isinstance(text, str) or not text.strip():
        raise ExtractionParseError("empty model response")

    # 1. Fast path: the whole response is already a JSON object.
    direct = _load_dict(text)
    if direct is not None:
        return direct

    # 2. Fenced code blocks, in document order.
    for match in _FENCE_RE.finditer(text):
        fenced = _load_dict(match.group(1))
        if fenced is not None:
            return fenced

    # 3. Scan for the first balanced object anywhere in the text.
    for start, ch in enumerate(text):
        if ch != "{":
            continue
        blob = _balanced_object(text, start)
        if blob is None:
            continue
        parsed = _load_dict(blob)
        if parsed is not None:
            return parsed

    raise ExtractionParseError(
        "no JSON object found in model response (first 200 chars: "
        f"{text.strip()[:200]!r})"
    )
