"""Parser protocol and registry.

A parser converts raw export text into a :class:`era.schema.Chat`. Parsers are
registered by format id and tried in order of specificity; ``auto`` picks the
highest-confidence guess. Adding a new export format means adding one module
that calls :func:`register`.
"""

from __future__ import annotations

from typing import ClassVar, Protocol, runtime_checkable

from era.schema import Chat, IngestReport


@runtime_checkable
class Parser(Protocol):
    """Structural protocol every parser must satisfy."""

    fmt: ClassVar[str]
    description: ClassVar[str]

    def sniff(self, text: str) -> float:
        """Return confidence in ``[0, 1]`` that this parser understands ``text``.

        Must be cheap, pure, and side-effect free: it is called once per
        registered parser during auto-detection.
        """
        ...

    def parse(self, text: str, *, source: str = "<memory>") -> Chat:
        """Parse ``text`` into a :class:`Chat`.

        Implementations must populate ``Chat.report`` with honest line counts
        (including skipped lines) and must raise :class:`ParseError` rather than
        returning a silently-truncated transcript.
        """
        ...


class ParseError(ValueError):
    """Raised when input cannot be parsed into a usable transcript."""


_REGISTRY: dict[str, Parser] = {}


def register(parser: Parser) -> Parser:
    """Register a parser instance under its ``fmt`` id."""
    fmt = getattr(parser, "fmt", None)
    if not fmt:
        raise ValueError(f"{parser!r} has no fmt attribute")
    if fmt in _REGISTRY:
        raise ValueError(f"parser already registered for format {fmt!r}")
    _REGISTRY[fmt] = parser
    return parser


def get(fmt: str) -> Parser:
    try:
        return _REGISTRY[fmt]
    except KeyError as exc:
        raise KeyError(f"no parser registered for {fmt!r}; known: {sorted(_REGISTRY)}") from exc


def available() -> dict[str, str]:
    """Map of format id -> description."""
    return {fmt: p.description for fmt, p in sorted(_REGISTRY.items())}


def detect(text: str) -> tuple[Parser, float]:
    """Pick the most confident parser. Ties break on registration order."""
    if not _REGISTRY:
        raise ParseError("no parsers registered")
    scored = [(p.sniff(text), fmt, p) for fmt, p in _REGISTRY.items()]
    scored.sort(key=lambda t: t[0], reverse=True)
    best_conf, _fmt, best = scored[0]
    if best_conf <= 0.0:
        raise ParseError("could not detect transcript format; specify --format explicitly")
    return best, best_conf


def parse_auto(text: str, *, source: str = "<memory>") -> Chat:
    parser, _conf = detect(text)
    return parser.parse(text, source=source)


def _reset_for_tests() -> None:  # pragma: no cover - test helper
    _REGISTRY.clear()


def build_report(
    *,
    source: str,
    fmt: str,
    parsed: int,
    total: int,
    warnings: list[str] | None = None,
    participants: int = 0,
) -> IngestReport:
    skipped = max(0, total - parsed)
    ratio = (skipped / total) if total else 0.0
    return IngestReport(
        source=source,
        fmt=fmt,
        messages_parsed=parsed,
        lines_total=total,
        lines_skipped=skipped,
        skipped_ratio=round(ratio, 4),
        warnings=tuple(warnings or ()),
        participants_seen=participants,
    )
