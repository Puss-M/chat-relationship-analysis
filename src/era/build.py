"""Convenience entry points for external tools (benchmark harness, notebooks).

These wrap :mod:`era.pipeline` into callables with stable, documented names so
that the evaluation harness and other consumers do not need to know internal
module paths.
"""

from __future__ import annotations

from typing import Any

from era.pipeline import analyse_text


def predict_chat(text: str, *, source: str = "<benchmark>") -> dict[str, Any]:
    """Return a plain-dict prediction (``label`` + ``scores``) for one transcript.

    The shape matches what ``eval.harness`` expects: ``{"label": str,
    "scores": {dimension: int}}``.
    """
    a = analyse_text(text, source=source)
    return {
        "label": a.label.value,
        "scores": {d.value: s.value for d, s in a.scorecard.scores.items()},
        # Extra context ignored by the harness, useful for debugging.
        "modifiers": [m.value for m in a.modifiers],
        "confidence": a.overall_confidence,
    }
