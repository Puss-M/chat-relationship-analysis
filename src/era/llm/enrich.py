"""Enrichment of a deterministic :class:`~era.schema.Assessment` with an LLM pass.

The contract is intentionally narrow and additive:

* the deterministic assessment is **never mutated** — every change produces a
  new object via ``model_copy``;
* a missing/unconfigured client is a no-op (``status="skipped"``) so the layer
  is safe to wire in unconditionally;
* a label override requires an explicit confidence threshold, a valid label,
  and (by default) is recorded in ``caveats`` so the artifact is auditable;
* LLM evidence is validated against the transcript — any quote that cannot be
  located in the referenced turn is dropped and a caveat explains why;
* a malformed model response degrades to the untouched deterministic
  assessment with ``status="parse_error"``.

Only the objects' *public data* is relied upon (duck-typed): the module does not
import the deterministic pipeline at module import time, so it stays importable
in isolation and in tests with zero network access.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from era.llm.base import (
    ExtractionParseError,
    LLMClient,
    LLMError,
    extract_json,
)
from era.llm.prompts import SYSTEM_PROMPT, build_analysis_prompt, build_excerpt
from era.schema import (
    Assessment,
    Chat,
    Dimension,
    Evidence,
    Modifier,
    RelationshipLabel,
    TheoryMapping,
)

__all__ = [
    "LLMSettings",
    "analyse_with_llm",
    "enrich_assessment",
]

_MAX_QUOTE = 500
_MAX_WHY = 300


@dataclass
class LLMSettings:
    """Knobs for how much authority the LLM layer is granted."""

    model: str = "unknown"
    min_confidence_to_override: float = 0.7
    allow_label_override: bool = True


# --------------------------------------------------------------------------- #
# Deterministic hint
# --------------------------------------------------------------------------- #


def _build_hint(assessment: Assessment) -> dict[str, Any]:
    """Flatten the deterministic judgement into a compact, JSON-safe hint."""
    scorecard = getattr(assessment, "scorecard", None)
    scores: dict[str, int] = {}
    if scorecard is not None:
        for dim in Dimension:
            try:
                scores[dim.name.lower()] = scorecard.value(dim)
            except (KeyError, AttributeError):  # pragma: no cover - defensive
                continue
    theory = getattr(assessment, "theory", None)
    theory_dict: dict[str, int] = {}
    if theory is not None:
        for axis in ("intimacy", "passion", "commitment", "reciprocity", "asymmetry", "extraction_risk"):
            value = getattr(theory, axis, None)
            if isinstance(value, int):
                theory_dict[axis] = value
    return {
        "label": assessment.label.value,
        "overall_confidence": round(float(assessment.overall_confidence), 3),
        "scores": scores,
        "theory": theory_dict,
    }


# --------------------------------------------------------------------------- #
# Coercion helpers
# --------------------------------------------------------------------------- #


def _as_str_list(value: Any, *, limit: int | None = None) -> list[str]:
    if not isinstance(value, (list, tuple)):
        return []
    out: list[str] = []
    for item in value:
        if isinstance(item, str) and item.strip():
            out.append(item.strip())
        if limit is not None and len(out) >= limit:
            break
    return out


def _coerce_confidence(value: Any) -> float:
    try:
        conf = float(value)
    except (TypeError, ValueError):
        return 0.0
    return min(max(conf, 0.0), 1.0)


def _coerce_label(value: Any) -> RelationshipLabel | None:
    if not isinstance(value, str):
        return None
    try:
        return RelationshipLabel(value.strip())
    except ValueError:
        return None


def _coerce_modifiers(value: Any) -> tuple[Modifier, ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    out: list[Modifier] = []
    for item in value:
        if not isinstance(item, str):
            continue
        try:
            modifier = Modifier(item.strip())
        except ValueError:
            continue
        if modifier not in out:
            out.append(modifier)
        if len(out) >= 2:
            break
    return tuple(out)


def _normalise(text: str) -> str:
    return " ".join(text.split()).lower()


def _quote_in_text(quote: str, text: str) -> bool:
    """Loose containment check tolerant of whitespace/ellipsis differences."""
    q = _normalise(quote)
    if not q:
        return False
    haystack = _normalise(text)
    if q in haystack:
        return True
    # Handle an elided quote like "a ... b" by checking both halves.
    if "..." in quote or "…" in quote:
        parts = [
            _normalise(p)
            for p in quote.replace("…", "...").split("...")
            if _normalise(p)
        ]
        return bool(parts) and all(p in haystack for p in parts)
    return False


def _coerce_evidence(
    items: Any,
    chat: Chat,
) -> tuple[list[Evidence], list[str]]:
    """Validate LLM evidence against the transcript.

    Returns the accepted evidence plus one caveat per rejected item, so a
    hallucinated quote is visible rather than silently trusted.
    """
    accepted: list[Evidence] = []
    caveats: list[str] = []
    if not isinstance(items, (list, tuple)):
        return accepted, caveats

    n = chat.n_messages
    for item in items:
        if not isinstance(item, dict):
            caveats.append("LLM evidence item was not an object; dropped.")
            continue
        turn = item.get("turn")
        quote = item.get("quote")
        why = item.get("why", "")
        if not isinstance(turn, int) or isinstance(turn, bool):
            caveats.append("LLM evidence had a non-integer turn; dropped.")
            continue
        if turn < 0 or turn >= n:
            caveats.append(
                f"LLM evidence referenced out-of-range turn {turn} "
                f"(chat has {n} turns); dropped."
            )
            continue
        if not isinstance(quote, str) or not quote.strip():
            caveats.append(f"LLM evidence at turn {turn} had an empty quote; dropped.")
            continue
        message = chat.messages[turn]
        if not _quote_in_text(quote, message.text):
            caveats.append(
                f"LLM quote for turn {turn} was not found in the message text; dropped."
            )
            continue
        try:
            evidence = Evidence(
                turn=turn,
                ts=message.ts,
                speaker=message.speaker,
                quote=quote.strip()[:_MAX_QUOTE],
                why=(str(why).strip() or "LLM-cited evidence")[:_MAX_WHY],
                signal="llm_qualitative",
                strength=0.7,
            )
        except (ValueError, TypeError):
            caveats.append(f"LLM evidence at turn {turn} failed validation; dropped.")
            continue
        accepted.append(evidence)
    return accepted, caveats


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        key = item.strip()
        if key and key not in seen:
            seen.add(key)
            out.append(key)
    return out


# --------------------------------------------------------------------------- #
# Core enrichment
# --------------------------------------------------------------------------- #


def enrich_assessment(
    assessment: Assessment,
    chat: Chat,
    client: LLMClient | None,
    settings: LLMSettings,
) -> tuple[Assessment, dict[str, Any]]:
    """Return a new assessment enriched by an LLM pass, plus run metadata.

    Args:
        assessment: the deterministic assessment to enrich (never mutated).
        chat: the transcript the assessment was derived from.
        client: an :class:`~era.llm.base.LLMClient`, or ``None`` to skip.
        settings: override policy and threshold.

    Returns:
        ``(new_assessment, metadata)``. ``metadata["status"]`` is one of
        ``"skipped"``, ``"ok"``, ``"override"``, ``"parse_error"``, or
        ``"llm_error"``. On any failure the returned assessment is the original
        object's content, unchanged.
    """
    meta: dict[str, Any] = {
        "status": "skipped",
        "model": settings.model,
        "raw_model_label": None,
        "agreement": None,
        "override_applied": False,
        "evidence_accepted": 0,
        "evidence_dropped": 0,
    }

    if client is None:
        return assessment, meta

    excerpt = build_excerpt(chat)
    hint = _build_hint(assessment)
    prompt = build_analysis_prompt(excerpt, hint)

    try:
        raw = client.complete(system=SYSTEM_PROMPT, user=prompt, max_tokens=1200)
    except LLMError as exc:
        meta["status"] = "llm_error"
        meta["error"] = str(exc)
        return assessment, meta

    try:
        payload = extract_json(raw)
    except ExtractionParseError as exc:
        meta["status"] = "parse_error"
        meta["error"] = str(exc)
        return assessment, meta

    if not isinstance(payload, dict):
        meta["status"] = "parse_error"
        meta["error"] = "model payload was not a JSON object"
        return assessment, meta

    deterministic_label = assessment.label
    raw_label = payload.get("label")
    meta["raw_model_label"] = raw_label if isinstance(raw_label, str) else None

    llm_label = _coerce_label(raw_label)
    llm_confidence = _coerce_confidence(payload.get("confidence", 0.0))
    llm_modifiers = _coerce_modifiers(payload.get("modifiers"))
    llm_narrative = payload.get("narrative")
    llm_caveats = _as_str_list(payload.get("caveats"))
    llm_risks = _as_str_list(payload.get("risks"))
    accepted_evidence, evidence_caveats = _coerce_evidence(payload.get("evidence"), chat)

    meta["evidence_accepted"] = len(accepted_evidence)
    meta["evidence_dropped"] = len(evidence_caveats)
    meta["confidence"] = llm_confidence
    meta["deterministic_label"] = deterministic_label.value
    meta["agreement"] = (llm_label is not None and llm_label is deterministic_label)

    # ---------------------------------------------------------------- updates
    updates: dict[str, Any] = {"method": "hybrid"}

    # Narrative: only ever write into theory.narrative (the free-text slot).
    theory: TheoryMapping = assessment.theory
    if isinstance(llm_narrative, str) and llm_narrative.strip():
        theory = theory.model_copy(update={"narrative": llm_narrative.strip()})
    updates["theory"] = theory

    override_applied = False
    override_caveat: str | None = None
    if (
        settings.allow_label_override
        and llm_label is not None
        and llm_confidence >= settings.min_confidence_to_override
    ):
        if llm_label is not deterministic_label:
            updates["label"] = llm_label
            updates["modifiers"] = llm_modifiers
            override_applied = True
            override_caveat = (
                f"LLM label override: {deterministic_label.value} -> {llm_label.value} "
                f"at confidence {llm_confidence:.2f} (threshold "
                f"{settings.min_confidence_to_override:.2f}); deterministic scores "
                "left unchanged."
            )
        else:
            # Agreement at high confidence: adopt modifiers only if deterministic
            # had none, still capped at two. Never expand beyond the schema.
            if llm_modifiers and not assessment.modifiers:
                updates["modifiers"] = llm_modifiers
            override_applied = False

    meta["override_applied"] = override_applied
    meta["status"] = "override" if override_applied else "ok"

    # Caveats: deterministic caveats preserved first, then LLM caveats, then
    # validation/override notes. Deduplicated, order-stable.
    merged_caveats = [
        *assessment.caveats,
        *llm_caveats,
        *evidence_caveats,
    ]
    if override_caveat:
        merged_caveats.append(override_caveat)
    if not accepted_evidence and payload.get("evidence"):
        merged_caveats.append("All LLM-cited evidence failed transcript validation.")
    updates["caveats"] = tuple(_dedupe(merged_caveats))

    # Evidence: deterministic evidence is authoritative; append validated LLM
    # evidence (deduplicated by turn+quote).
    if accepted_evidence:
        existing = {(e.turn, e.quote) for e in assessment.evidence}
        extra = [e for e in accepted_evidence if (e.turn, e.quote) not in existing]
        updates["evidence"] = (*assessment.evidence, *extra)

    # Risks: fold LLM risks into risk_note without clobbering a deterministic one.
    if llm_risks:
        joined = "; ".join(llm_risks)
        if assessment.risk_note:
            updates["risk_note"] = f"{assessment.risk_note} | LLM-flagged: {joined}"
        else:
            updates["risk_note"] = f"LLM-flagged: {joined}"

    new_assessment = assessment.model_copy(update=updates)
    return new_assessment, meta


# --------------------------------------------------------------------------- #
# One-shot entry point
# --------------------------------------------------------------------------- #


def analyse_with_llm(
    text: str,
    client: LLMClient | None,
    *,
    fmt: str | None = None,
    settings: LLMSettings | None = None,
) -> tuple[Assessment, dict[str, Any]]:
    """Run the deterministic pipeline, then the optional LLM enrichment pass.

    The deterministic pipeline is imported lazily so this module can be
    imported (and its helpers tested) even when the scoring layer is
    incomplete or absent.

    Raises:
        RuntimeError: if the deterministic core cannot be imported, with a
            message telling the caller what to do.
    """
    try:
        from era.pipeline import analyse_chat, parse_text
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "the deterministic pipeline (era.pipeline) is unavailable; "
            "install or complete the core package before using the LLM layer"
        ) from exc

    active_settings = settings or LLMSettings()
    chat = parse_text(text, fmt=fmt)
    base = analyse_chat(chat)
    return enrich_assessment(base, chat, client, active_settings)
