"""Continuous-to-rubric mapping and confidence estimation.

Two small pure helpers shared by every dimension:

* :func:`bucket` maps a continuous ``0..1`` "goodness/intensity" signal onto the
  integer ``0..5`` rubric scale using :data:`era.config.RUBRIC_BOUNDS`.
* :func:`confidence_from_features` turns transcript-level quality signals
  (volume, parse skip ratio, timestamp availability) into a ``0..1`` confidence
  that is capped so the deterministic layer never claims certainty.
"""

from __future__ import annotations

from era.config import MIN_MESSAGES_FOR_CONFIDENCE, RUBRIC_BOUNDS

MAX_CONFIDENCE = 0.95
MIN_CONFIDENCE = 0.0


def _clamp01(x: float) -> float:
    """Clamp ``x`` into ``[0.0, 1.0]``; non-finite input becomes ``0.0``."""
    if x != x:  # NaN
        return 0.0
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x


def bucket(continuous: float, bounds: tuple[float, ...] = RUBRIC_BOUNDS) -> int:
    """Map a continuous ``0..1`` value onto the integer rubric scale ``0..5``.

    ``bounds`` are half-open ascending thresholds: ``continuous < bounds[0]``
    yields ``0``, ``continuous < bounds[1]`` yields ``1``, ..., and anything at
    or above ``bounds[-1]`` yields ``len(bounds)`` (i.e. ``5`` for the default
    five-bound tuple). Mapping is monotonic non-decreasing by construction.

    The input is clamped to ``[0, 1]`` first, so out-of-range or NaN values
    degrade to ``0``/``5`` rather than raising.
    """
    x = _clamp01(continuous)
    for i, threshold in enumerate(bounds):
        if x < threshold:
            return i
    return len(bounds)


def confidence_from_features(
    n_messages: int,
    skipped_ratio: float,
    has_timestamps: bool,
) -> float:
    """Estimate how much to trust a deterministic score for this transcript.

    More messages and timestamps raise confidence; a high parse skip ratio
    lowers it. The result is clamped to ``[0.0, 0.95]`` because heuristics are
    never fully certain. ``MIN_MESSAGES_FOR_CONFIDENCE`` is the volume at which
    the volume term saturates.
    """
    volume = _clamp01(max(n_messages, 0) / float(MIN_MESSAGES_FOR_CONFIDENCE))
    skip = _clamp01(skipped_ratio)
    ts_bonus = 1.0 if has_timestamps else 0.0

    confidence = 0.22 + 0.58 * volume + 0.15 * ts_bonus - 0.45 * skip
    if confidence < MIN_CONFIDENCE:
        return MIN_CONFIDENCE
    if confidence > MAX_CONFIDENCE:
        return MAX_CONFIDENCE
    return confidence
