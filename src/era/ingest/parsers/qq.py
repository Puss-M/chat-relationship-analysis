"""QQ message-export parser.

Format
------
A QQ export uses a banner, optional per-conversation metadata, and bare date
headers that establish the date for the ``HH:MM`` message lines that follow::

    === 聊天记录 ===
    时间: 2026/04/11 20:15:02
    昵称: 苏岸
    20:15 苏岸: 在干嘛呀
    20:15 我: 刚下班
    ...
    2026/04/12 07:40:01
    07:40 苏岸: 早呀 今天也要开心

* A ``时间:`` line sets the current date (its clock is conversation metadata;
  each message line carries its own ``HH:MM``).
* A bare ``YYYY/MM/DD HH:MM:SS`` line sets the current date.
* ``HH:MM 昵称: text`` lines are messages; they inherit the current date. If no
  date has been seen yet their ``ts`` is ``None``.

Speaker convention
------------------
``Speaker.A`` is the transcript owner: an explicit self marker (``我`` / ``me``
/ ``self`` / ``自己``) wins, otherwise the first distinct sender is ``A``. In
the canonical fixture ``我`` is the owner, so ``我`` is ``A`` and ``苏岸`` is
``B``.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import ClassVar

from era.ingest.base import ParseError, build_report
from era.schema import Chat, Message, Speaker

_BANNER_RE = re.compile(r"^===\s*聊天记录\s*===$")
_TIME_RE = re.compile(r"^时间:\s*(?P<ts>\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2})\s*$")
_DATE_RE = re.compile(r"^(?P<ts>\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2})\s*$")
_NAME_RE = re.compile(r"^昵称:\s*(?P<name>.+?)\s*$")
_MSG_RE = re.compile(r"^(?P<hm>\d{2}:\d{2})\s+(?P<name>[^:]+?):\s?(?P<text>.*)$")
_TS_FMT = "%Y/%m/%d %H:%M:%S"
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


class QQParser:
    """Parser for QQ exports with a banner, date headers, and HH:MM message lines."""

    fmt: ClassVar[str] = "qq"
    description: ClassVar[str] = "QQ export: '=== 聊天记录 ===', '时间:'/bare date headers, 'HH:MM Name: text'"

    def sniff(self, text: str) -> float:
        lines = [line.strip() for line in text.splitlines()]
        if any(_BANNER_RE.match(line) for line in lines):
            base = 0.75
        elif any(_TIME_RE.match(line) for line in lines):
            base = 0.6
        else:
            return 0.0
        msg_lines = sum(1 for line in lines if _MSG_RE.match(line))
        date_lines = sum(1 for line in lines if _DATE_RE.match(line) or _TIME_RE.match(line))
        if msg_lines < 2 or date_lines < 1:
            return 0.0
        return min(0.96, base + 0.02 * msg_lines)

    def parse(self, text: str, *, source: str = "<memory>") -> Chat:
        lines = text.splitlines()
        order: list[str] = []
        rows: list[tuple[datetime | None, str, str, int]] = []
        current_date: date | None = None
        warnings: list[str] = []

        for lineno, raw in enumerate(lines, 1):
            line = raw.strip()
            if not line:
                continue
            if _BANNER_RE.match(line):
                continue
            m_time = _TIME_RE.match(line)
            if m_time:
                try:
                    current_date = datetime.strptime(m_time.group("ts"), _TS_FMT).date()
                except ValueError:
                    warnings.append(f"line {lineno}: bad 时间 value")
                continue
            m_date = _DATE_RE.match(line)
            if m_date:
                try:
                    current_date = datetime.strptime(m_date.group("ts"), _TS_FMT).date()
                except ValueError:
                    warnings.append(f"line {lineno}: bad date header")
                continue
            m_name = _NAME_RE.match(line)
            if m_name:
                name = m_name.group("name")
                if name not in order:
                    order.append(name)
                continue
            m_msg = _MSG_RE.match(line)
            if not m_msg:
                continue
            name = m_msg.group("name").strip()
            if name not in order:
                order.append(name)
            body = m_msg.group("text").strip()
            if not body:
                continue
            ts: datetime | None = None
            if current_date is not None:
                try:
                    clock = datetime.strptime(m_msg.group("hm"), "%H:%M").time()
                    ts = datetime.combine(current_date, clock)
                except ValueError:
                    ts = None
            rows.append((ts, name, body, lineno))

        if not order:
            raise ParseError("qq: no speakers found")
        if len(rows) < 2:
            raise ParseError(f"qq: parsed only {len(rows)} message(s); need at least 2")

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
