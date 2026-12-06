"""Generic pipe-delimited transcript parser.

Format
------
A neutral one-message-per-line layout with three pipe-separated fields::

    YYYY-MM-DD HH:MM:SS | Name | text

This is the fallback for exports we cannot attribute to a known app. The
timestamp is mandatory per line; the name and the body may contain spaces (the
body may even contain additional ``|`` characters, which are preserved).

Speaker convention
------------------
``Speaker.A`` is the transcript owner. An explicit self marker (``我`` / ``me``
/ ``self`` / ``自己``) wins; otherwise the FIRST distinct sender encountered is
``A``. In the canonical fixture ``周牧`` speaks first but ``我`` appears in the
file, so the self marker wins: ``A = 我`` and ``B = 周牧``.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import ClassVar

from era.ingest.base import ParseError, build_report
from era.schema import Chat, Message, Speaker

_LINE_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\s*\|\s*(?P<name>[^|]+?)\s*\|\s?(?P<text>.*)$"
)
_TS_FMT = "%Y-%m-%d %H:%M:%S"
_SELF_MARKERS = frozenset({"我", "me", "self", "自己", "myself"})


def _is_self(name: str) -> bool:
    return name.strip().lower() in _SELF_MARKERS


def _resolve_speakers(names: list[str]) -> dict[str, Speaker]:
    """Map each distinct sender name to A/B under the project convention."""
    if not names:
        return {}
    for name in names:
        if _is_self(name):
            other = next((n for n in names if n != name), None)
            mapping = {name: Speaker.A}
            if other is not None:
                mapping[other] = Speaker.B
            return mapping
    return {name: (Speaker.A if i == 0 else Speaker.B) for i, name in enumerate(names)}


class GenericPipeParser:
    """Parser for the neutral ``timestamp | name | text`` layout."""

    fmt: ClassVar[str] = "generic"
    description: ClassVar[str] = "Generic pipe layout: 'YYYY-MM-DD HH:MM:SS | Name | text'"

    def sniff(self, text: str) -> float:
        matches = sum(1 for line in text.splitlines() if _LINE_RE.match(line.strip()))
        if matches < 2:
            return 0.0
        return min(0.96, 0.65 + 0.02 * matches)

    def parse(self, text: str, *, source: str = "<memory>") -> Chat:
        lines = text.splitlines()
        order: list[str] = []
        rows: list[tuple[datetime | None, str, str, int]] = []
        warnings: list[str] = []

        for lineno, raw in enumerate(lines, 1):
            line = raw.strip()
            if not line:
                continue
            match = _LINE_RE.match(line)
            if not match:
                continue
            ts: datetime | None
            try:
                ts = datetime.strptime(match.group("ts"), _TS_FMT)
            except ValueError:
                ts = None
                warnings.append(f"line {lineno}: bad timestamp {match.group('ts')!r}")
            name = match.group("name").strip()
            if name not in order:
                order.append(name)
            body = match.group("text").strip()
            if not body:
                continue
            rows.append((ts, name, body, lineno))

        if not order:
            raise ParseError("generic: no speakers found")
        if len(rows) < 2:
            raise ParseError(f"generic: parsed only {len(rows)} message(s); need at least 2")

        mapping = _resolve_speakers(order)
        messages = tuple(
            Message(
                turn=i,
                ts=ts,
                speaker=mapping.get(name, Speaker.UNKNOWN),
                text=body,
                source_line=lineno,
            )
            for i, (ts, name, body, lineno) in enumerate(rows)
        )

        report = build_report(
            source=source,
            fmt=self.fmt,
            parsed=len(messages),
            total=len(lines),
            warnings=warnings,
            participants=len(order),
        )
        return Chat(messages=messages, report=report)
