"""WhatsApp chat-export parser (iOS/Android text export).

Format
------
WhatsApp's "Export chat" produces one message per line::

    [M/D/YYYY, h:mm:ss AM/PM] Name: text

The timestamp sits inside square brackets, uses ``M/D/YYYY`` (month first) and a
12-hour clock with an ``AM``/``PM`` suffix. The sender name follows the closing
bracket and is separated from the body by ``": "``.

Speaker convention
------------------
``Speaker.A`` is the transcript owner. WhatsApp exports rarely mark the owner, so
the rule is: an explicit self marker (``我`` / ``me`` / ``self`` / ``自己``) wins
if present; otherwise the FIRST distinct sender encountered is ``A`` and the
other party is ``B``. In the canonical fixture ``Alex`` speaks first, so
``A = Alex`` and ``B = Sam``.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import ClassVar

from era.ingest.base import ParseError, build_report
from era.schema import Chat, Message, Speaker

_LINE_RE = re.compile(
    r"^\[(?P<ts>\d{1,2}/\d{1,2}/\d{4}, \d{1,2}:\d{2}:\d{2}\s*[APap][Mm])\]\s*"
    r"(?P<name>[^:]+?):\s?(?P<text>.*)$"
)
_TS_FORMATS = ("%m/%d/%Y, %I:%M:%S %p", "%m/%d/%Y, %I:%M %p")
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


def _parse_ts(raw: str) -> datetime | None:
    cleaned = " ".join(raw.split())
    for fmt in _TS_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt)
        except ValueError:
            continue
    return None


class WhatsAppParser:
    """Parser for WhatsApp one-message-per-line exports."""

    fmt: ClassVar[str] = "whatsapp"
    description: ClassVar[str] = "WhatsApp export: '[M/D/YYYY, h:mm:ss AM/PM] Name: text'"

    def sniff(self, text: str) -> float:
        matches = sum(1 for line in text.splitlines() if _LINE_RE.match(line.strip()))
        if matches < 2:
            return 0.0
        return min(0.97, 0.7 + 0.02 * matches)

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
            ts = _parse_ts(match.group("ts"))
            if ts is None:
                warnings.append(f"line {lineno}: unparseable timestamp {match.group('ts')!r}")
            name = match.group("name").strip()
            if name not in order:
                order.append(name)
            body = match.group("text").strip()
            if not body:
                continue
            rows.append((ts, name, body, lineno))

        if not order:
            raise ParseError("whatsapp: no speakers found")
        if len(rows) < 2:
            raise ParseError(f"whatsapp: parsed only {len(rows)} message(s); need at least 2")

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
