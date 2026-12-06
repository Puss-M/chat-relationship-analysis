"""WeChat Windows export parser.

Format
------
A WeChat desktop export writes one message as a header line followed by its
body, with a blank line between messages::

    YYYY-MM-DD HH:MM:SS 昵称
    message body (may span several lines)
    <blank line>
    YYYY-MM-DD HH:MM:SS 昵称
    ...

The header carries both the timestamp and the sender name; the body is every
non-header line up to the next header or a blank separator.

Speaker convention
------------------
``Speaker.A`` is always the transcript owner. A sender whose name is an explicit
self marker (``我`` / ``me`` / ``self`` / ``自己``) is mapped to ``A``; if no
such marker exists, the first distinct sender encountered is ``A`` and the other
is ``B``. In the canonical fixture ``我`` is the owner, so ``我`` is ``A`` and
the other party is ``B``.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import ClassVar, TypedDict

from era.ingest.base import ParseError, build_report
from era.schema import Chat, Message, Speaker


class _Block(TypedDict):
    """One message under construction, before speaker resolution."""

    ts: datetime | None
    name: str
    parts: list[str]
    line: int


_HEADER_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})[ \t]+(?P<name>[^\s|:]+)\s*$"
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
    # No explicit self marker: first seen is A, the rest are B.
    return {name: (Speaker.A if i == 0 else Speaker.B) for i, name in enumerate(names)}


class WeChatParser:
    """Parser for WeChat Windows desktop exports."""

    fmt: ClassVar[str] = "wechat"
    description: ClassVar[str] = "WeChat Windows export: 'YYYY-MM-DD HH:MM:SS Name' header then body"

    def sniff(self, text: str) -> float:
        headers = sum(1 for line in text.splitlines() if _HEADER_RE.match(line))
        if headers < 2:
            return 0.0
        return min(0.95, 0.55 + 0.02 * headers)

    def parse(self, text: str, *, source: str = "<memory>") -> Chat:
        lines = text.splitlines()
        order: list[str] = []
        blocks: list[_Block] = []
        current: _Block | None = None

        def flush() -> None:
            nonlocal current
            if current is not None:
                blocks.append(current)
                current = None

        for lineno, line in enumerate(lines, 1):
            match = _HEADER_RE.match(line)
            if match:
                flush()
                name = match.group("name")
                try:
                    ts: datetime | None = datetime.strptime(match.group("ts"), _TS_FMT)
                except ValueError:
                    ts = None
                current = {"ts": ts, "name": name, "parts": [], "line": lineno}
                if name not in order:
                    order.append(name)
                continue
            if not line.strip():
                flush()
                continue
            if current is None:
                # Preamble before the first header is ignored (counted as skipped).
                continue
            current["parts"].append(line.strip())

        flush()

        if not blocks:
            raise ParseError(f"{self.fmt}: no messages found")

        mapping = _resolve_speakers(order)
        messages: list[Message] = []
        for block in blocks:
            body = "\n".join(block["parts"]).strip()
            if not body:
                continue
            speaker = mapping.get(block["name"], Speaker.UNKNOWN)
            messages.append(
                Message(
                    turn=len(messages),
                    ts=block["ts"],
                    speaker=speaker,
                    text=body,
                    source_line=block["line"],
                )
            )

        if not order:
            raise ParseError(f"{self.fmt}: no speakers found")
        if len(messages) < 2:
            raise ParseError(
                f"{self.fmt}: parsed only {len(messages)} message(s); need at least 2"
            )

        report = build_report(
            source=source,
            fmt=self.fmt,
            parsed=len(messages),
            total=len(lines),
            participants=len(order),
        )
        return Chat(messages=tuple(messages), report=report)
