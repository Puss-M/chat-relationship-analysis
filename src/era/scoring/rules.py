"""Deterministic label and modifier rules.

The single public entry point is :func:`assign_label`. It maps the five integer
rubric scores onto exactly one :class:`~era.schema.RelationshipLabel` and at most
two :class:`~era.schema.Modifier` values.

Decision tree (first match wins, evaluated top to bottom)
---------------------------------------------------------
1. ``EXCHANGE_IMBALANCE_RISK >= 3`` and ``EMOTIONAL_RECIPROCITY <= 2``
   -> ``ONE_SIDED_SUPPORT``.
2. ``BOUNDARY_CROSSING >= 4`` and ``REAL_WORLD_PROGRESSION >= 3``
   -> ``CLEAR_ESCALATION``.
3. ``BOUNDARY_CROSSING >= 3`` and ``REAL_WORLD_PROGRESSION <= 2``
   -> ``AMBIGUOUS_FLIRTATION``.
4. ``MUTUAL_INITIATIVE >= 3`` and ``EMOTIONAL_RECIPROCITY >= 3`` and
   ``BOUNDARY_CROSSING <= 2`` -> ``HIGH_TRUST_FRIEND``.
5. ``REAL_WORLD_PROGRESSION <= 1`` and ``BOUNDARY_CROSSING <= 1`` and
   ``MUTUAL_INITIATIVE >= 2`` -> ``LEARNING_PARTNER``.
6. Otherwise -> ``POLITE_COOPERATION``.

Modifier priority (highest first, at most two kept)
---------------------------------------------------
1. ``EMOTIONAL_DEPENDENCY_SIGNS`` — risk score ``>= 3``.
2. ``MILD_IMBALANCE`` — risk score ``== 2``.
3. ``HIGH_ADMIRATION`` — ``modifiers_hint["praise"]`` (total praise) is at or
   above :data:`HIGH_ADMIRATION_PRAISE_THRESHOLD`, or the hint carries a truthy
   ``praise_high`` flag.
4. ``INCREASING_IN_PERSON`` — ``modifiers_hint["invite_both_sides"]`` truthy.
5. ``BIDIRECTIONAL_RESOURCE_EXCHANGE`` — ``modifiers_hint["request_both_sides"]``
   truthy.

``modifiers_hint`` is a plain mapping. Missing keys are treated as absent. This
keeps the rule layer a pure function of scores plus a small, documented hint
dict, rather than reaching back into the feature layer.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from era.config import KEYS
from era.schema import Dimension, Modifier, RelationshipLabel

HIGH_ADMIRATION_PRAISE_THRESHOLD = 2.0

MODIFIER_PRIORITY: tuple[Modifier, ...] = (
    Modifier.EMOTIONAL_DEPENDENCY_SIGNS,
    Modifier.MILD_IMBALANCE,
    Modifier.HIGH_ADMIRATION,
    Modifier.INCREASING_IN_PERSON,
    Modifier.BIDIRECTIONAL_RESOURCE_EXCHANGE,
)

MAX_MODIFIERS = 2


def _scores_by_name(scores: Mapping[Dimension, int]) -> dict[str, int]:
    """Re-key integer scores by ``Dimension.name`` for readable rule checks."""
    return {d.name: int(v) for d, v in scores.items()}


def _select_label(s: Mapping[str, int], ctx: Mapping[str, float] | None = None) -> RelationshipLabel:
    """Apply the documented decision tree to name-keyed scores.

    ``ctx`` optionally carries raw feature values used to *guard* a branch: a
    high imbalance score driven purely by task requests (a normal working
    relationship) must not be read as emotional extraction. When ``ctx`` is
    absent the branch conditions fall back to scores only.
    """
    ctx = ctx or {}
    risk = s.get(Dimension.EXCHANGE_IMBALANCE_RISK.name, 0)
    reciprocity = s.get(Dimension.EMOTIONAL_RECIPROCITY.name, 0)
    boundary = s.get(Dimension.BOUNDARY_CROSSING.name, 0)
    progression = s.get(Dimension.REAL_WORLD_PROGRESSION.name, 0)
    initiative = s.get(Dimension.MUTUAL_INITIATIVE.name, 0)

    # Emotional extraction requires a real emotional channel to exist. Task-only
    # asymmetry in an otherwise collaborative chat is not "one-sided support";
    # a single stray courtesy ("辛苦") is not an emotional channel either.
    emotional_events = (
        ctx.get(KEYS.SUPPORT_GIVEN_A, 0.0)
        + ctx.get(KEYS.SUPPORT_GIVEN_B, 0.0)
        + ctx.get(KEYS.DISCLOSURE_A, 0.0)
        + ctx.get(KEYS.DISCLOSURE_B, 0.0)
    )
    has_emotional_channel = emotional_events >= 2.0
    # If context is provided, require the emotional channel for this label.
    one_sided_ok = (risk >= 3 and reciprocity <= 2) and (has_emotional_channel or not ctx)

    if one_sided_ok:
        return RelationshipLabel.ONE_SIDED_SUPPORT
    # Clear escalation: strong boundary crossing, OR a solid romantic signal
    # backed by strong real-world progression (concrete meets, exclusivity, and
    # offline movement together mean it is no longer merely "ambiguous").
    if (boundary >= 4 and progression >= 3) or (boundary >= 3 and progression >= 4):
        return RelationshipLabel.CLEAR_ESCALATION
    if boundary >= 3 and progression <= 2:
        return RelationshipLabel.AMBIGUOUS_FLIRTATION

    # Non-romantic region. Decision is a two-axis grid:
    #   depth  = initiative (how mutually invested the interaction is)
    #   warmth = reciprocity (how much emotional exchange flows)
    # Boundary is already known to be low here.
    learning_cues = ctx.get(KEYS.LEARNING_CUES, 0.0) if ctx else 0.0
    work_cues = ctx.get(KEYS.WORK_CUES, 0.0) if ctx else 0.0
    is_learning = bool(ctx) and learning_cues > work_cues and learning_cues > 0

    # High-trust friendship is defined by emotional reciprocity, not by who
    # opens sessions most. Require warmth (reciprocity >= 3) and at least mild
    # mutual initiative; a lopsided opener count must not demote a warm bond.
    if reciprocity >= 3 and boundary <= 2 and initiative >= 2:
        return RelationshipLabel.HIGH_TRUST_FRIEND

    if initiative >= 3 and boundary <= 2 and is_learning and reciprocity < 3:
        return RelationshipLabel.LEARNING_PARTNER
    if initiative >= 2 and boundary <= 1 and progression <= 1 and is_learning:
        return RelationshipLabel.LEARNING_PARTNER
    return RelationshipLabel.POLITE_COOPERATION


def _hint_truthy(hint: Mapping[str, Any], key: str) -> bool:
    return bool(hint.get(key, False))


def _select_modifiers(scores: Mapping[Dimension, int], hint: Mapping[str, Any]) -> list[Modifier]:
    """Collect candidate modifiers in priority order, then cap at two."""
    risk = int(scores.get(Dimension.EXCHANGE_IMBALANCE_RISK, 0))
    praise = hint.get("praise")
    # `hint` is untyped JSON, so `praise` may be absent, None, or a string. The
    # guard has to reject non-numeric values before the conversion, because
    # `float(None)` raises TypeError and a bare try/except leaves the type
    # checker unable to see that the branch is narrowed.
    praise_high = (
        isinstance(praise, (int, float)) and not isinstance(praise, bool)
        and float(praise) >= HIGH_ADMIRATION_PRAISE_THRESHOLD
    )
    praise_high = praise_high or _hint_truthy(hint, "praise_high")

    active: dict[Modifier, bool] = {
        Modifier.EMOTIONAL_DEPENDENCY_SIGNS: risk >= 3,
        Modifier.MILD_IMBALANCE: risk == 2,
        Modifier.HIGH_ADMIRATION: praise_high,
        Modifier.INCREASING_IN_PERSON: _hint_truthy(hint, "invite_both_sides"),
        Modifier.BIDIRECTIONAL_RESOURCE_EXCHANGE: _hint_truthy(hint, "request_both_sides"),
    }

    selected = [m for m in MODIFIER_PRIORITY if active[m]]
    return selected[:MAX_MODIFIERS]


def assign_label(
    scores: dict[Dimension, int],
    modifiers_hint: Mapping[str, Any] | None = None,
) -> tuple[RelationshipLabel, list[Modifier]]:
    """Return the single main label plus up to two modifiers.

    Parameters
    ----------
    scores:
        Integer ``0..5`` score per :class:`~era.schema.Dimension`. Missing
        dimensions default to ``0``.
    modifiers_hint:
        Optional mapping understood by the modifier rules (see module
        docstring). ``None`` is treated as an empty mapping.
    """
    hint: Mapping[str, Any] = modifiers_hint or {}
    by_name = _scores_by_name(scores)
    ctx = hint.get("_context") if isinstance(hint.get("_context"), Mapping) else None
    label = _select_label(by_name, ctx)
    modifiers = _select_modifiers(scores, hint)
    return label, modifiers
