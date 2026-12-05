"""Feature extraction pipeline: run every extractor and merge the results."""

from __future__ import annotations

from era.config import KEYS
from era.features.base import Extractor, FeatureBundle
from era.features.extractors import (
    AffectExtractor,
    BoundaryExtractor,
    ExchangeExtractor,
    InitiativeExtractor,
    StructuralExtractor,
    TemporalExtractor,
)
from era.schema import Chat

_EXTRACTORS: tuple[Extractor, ...] = (
    StructuralExtractor(),
    InitiativeExtractor(),
    AffectExtractor(),
    BoundaryExtractor(),
    ExchangeExtractor(),
    TemporalExtractor(),
)


def extractors() -> tuple[Extractor, ...]:
    """The ordered default extractor set (deterministic)."""
    return _EXTRACTORS


def extract_all(chat: Chat) -> FeatureBundle:
    """Run all extractors over ``chat`` and merge into one bundle.

    Every numeric key that could be computed is present in ``bundle.values``.
    Any feature that was skipped or degraded (e.g. latency without timestamps)
    gets a human-readable entry in ``bundle.notes``. Missing values are filled
    with ``0.0`` so downstream scorers always see a complete vector.
    """
    merged = FeatureBundle()
    for extractor in _EXTRACTORS:
        merged.merge(extractor.extract(chat))

    expected = {
        v for k, v in vars(KEYS).items() if not k.startswith("_") and isinstance(v, str)
    }
    missing = expected - set(merged.values)
    for key in sorted(missing):
        merged.values[key] = 0.0
    if missing:
        merged.notes.append(
            f"features not emitted, zeroed: {', '.join(sorted(missing))}"
        )

    return merged
