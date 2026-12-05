"""Feature extraction protocol.

A feature extractor consumes a :class:`era.schema.Chat` and emits:

* ``values`` — a flat ``dict[str, float]`` keyed by :class:`era.config.FeatureKeys`
* ``evidence`` — zero or more :class:`era.schema.Evidence` objects, each tagged
  with the ``signal`` key it supports.

Extractors are pure functions of the chat (deterministic, no I/O, no clock).
They must never raise on odd-but-valid input; degrade gracefully and record a
note instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from era.schema import Chat, Evidence


@dataclass
class FeatureBundle:
    """Result of running one or more extractors over a chat."""

    values: dict[str, float] = field(default_factory=dict)
    evidence: list[Evidence] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def merge(self, other: FeatureBundle) -> FeatureBundle:
        self.values.update(other.values)
        self.evidence.extend(other.evidence)
        self.notes.extend(other.notes)
        return self


@runtime_checkable
class Extractor(Protocol):
    """Every extractor declares a name and emits a :class:`FeatureBundle`."""

    name: str

    def extract(self, chat: Chat) -> FeatureBundle: ...


def is_question(text: str) -> bool:
    """Cheap question detector shared by initiative and follow-up features."""
    from era.config import QUESTION_MARKERS

    low = text.lower()
    return any(m in low for m in QUESTION_MARKERS)
