"""Top-level pipeline: raw text -> Assessment.

This is the one function most callers need:

    from era.pipeline import analyse_text
    assessment = analyse_text(open("chat.txt").read())

The pipeline is deliberately thin and deterministic:

    parse -> extract features -> score -> assemble assessment

Optional layers (LLM qualitative pass, report rendering) are separate modules
that take an :class:`~era.schema.Assessment` and enrich or format it; they never
change the deterministic core. That separation is what makes the benchmark
reproducible.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from era.config import MIN_MESSAGES_ABSOLUTE, MIN_MESSAGES_FOR_CONFIDENCE
from era.features.pipeline import extract_all
from era.ingest.base import ParseError, detect
from era.ingest.registry import load_default_parsers
from era.schema import Assessment, Chat
from era.scoring.assemble import assemble_assessment

_LOADED = False


def _ensure_parsers() -> None:
    global _LOADED
    if not _LOADED:
        load_default_parsers()
        _LOADED = True


def parse_text(text: str, *, fmt: str | None = None, source: str = "<memory>") -> Chat:
    """Parse raw export text into a :class:`Chat`.

    ``fmt=None`` auto-detects. Raises :class:`ParseError` when nothing fits.
    """
    _ensure_parsers()
    if fmt is not None:
        from era.ingest.base import get

        return get(fmt).parse(text, source=source)
    parser, _conf = detect(text)
    return parser.parse(text, source=source)


def analyse_chat(chat: Chat, *, source: str = "", method: Literal["deterministic"] = "deterministic") -> Assessment:
    """Run feature extraction + scoring on an already-parsed chat."""
    if chat.n_messages < MIN_MESSAGES_ABSOLUTE:
        raise ParseError(
            f"transcript has only {chat.n_messages} messages; at least "
            f"{MIN_MESSAGES_ABSOLUTE} are required for any assessment"
        )
    bundle = extract_all(chat)
    if chat.n_messages < MIN_MESSAGES_FOR_CONFIDENCE:
        bundle.notes.append(
            f"only {chat.n_messages} messages (< {MIN_MESSAGES_FOR_CONFIDENCE}); "
            "confidence reduced"
        )
    src = source or (chat.report.source if chat.report else "")
    assessment = assemble_assessment(chat, bundle, source=src, method=method)
    return assessment.model_copy(update={"generated_at": datetime.now(timezone.utc)})


def analyse_text(
    text: str,
    *,
    fmt: str | None = None,
    source: str = "<memory>",
) -> Assessment:
    """One-shot convenience: parse + analyse."""
    chat = parse_text(text, fmt=fmt, source=source)
    return analyse_chat(chat, source=source)


def analyse_file(path: str, *, fmt: str | None = None) -> Assessment:
    """Read a file from disk and analyse it."""
    from pathlib import Path

    p = Path(path)
    text = p.read_text(encoding="utf-8", errors="replace")
    return analyse_text(text, fmt=fmt, source=str(p))
