"""Scorecard construction and theory mapping.

The deterministic scorer turns a :class:`~era.features.base.FeatureBundle` into
a :class:`~era.schema.Scorecard` — one :class:`~era.schema.Score` per
:class:`~era.schema.Dimension` — and maps those scores plus raw features onto a
:class:`~era.schema.TheoryMapping` (Sternberg triangle + social exchange).

Everything here is pure: no I/O, no clock, no LLM. Each score carries the
continuous ``raw`` value, the bucketed ``value``, a confidence derived from
transcript quality, a numeric rationale, and the subset of bundle evidence whose
``signal`` belongs to that dimension.
"""



from __future__ import annotations

from collections.abc import Iterable

from era.config import KEYS
from era.features.base import FeatureBundle
from era.schema import (
    Chat,
    Dimension,
    Evidence,
    Score,
    Scorecard,
    TheoryMapping,
)
from era.scoring import dimensions as dims
from era.scoring.bucket import bucket, confidence_from_features

# Signals (Evidence.signal) that justify each dimension. Matching is
# case-insensitive and substring-based, so an extractor may tag evidence
# ``"initiative_balance"`` or just ``"initiative"``.
DIMENSION_SIGNALS: dict[Dimension, tuple[str, ...]] = {
    Dimension.MUTUAL_INITIATIVE: ("initiative", "init", "followup", "follow_up"),
    Dimension.EMOTIONAL_RECIPROCITY: ("support", "disclosure", "positive", "affect"),
    Dimension.REAL_WORLD_PROGRESSION: ("invite", "real_world", "meeting", "progression"),
    Dimension.BOUNDARY_CROSSING: ("flirt", "exclusiv", "romance", "boundary"),
    Dimension.EXCHANGE_IMBALANCE_RISK: ("request", "task", "extraction", "imbalance", "support"),
}

# Dimension -> its scoring function.
_DIM_FUNCS = {
    Dimension.MUTUAL_INITIATIVE: dims.mutual_initiative,
    Dimension.EMOTIONAL_RECIPROCITY: dims.emotional_reciprocity,
    Dimension.REAL_WORLD_PROGRESSION: dims.real_world_progression,
    Dimension.BOUNDARY_CROSSING: dims.boundary_crossing,
    Dimension.EXCHANGE_IMBALANCE_RISK: dims.exchange_imbalance_risk,
}


def _has_timestamps(bundle: FeatureBundle) -> bool:
    """Timestamps exist iff any evidence carries a ``ts``."""
    return any(ev.ts is not None for ev in bundle.evidence)


def _skipped_ratio(chat: Chat) -> float:
    report = chat.report
    if report is None:
        return 0.0
    return report.skipped_ratio


def _evidence_for(dimension: Dimension, evidence: Iterable[Evidence]) -> tuple[Evidence, ...]:
    """Select evidence whose ``signal`` matches any keyword for the dimension."""
    keywords = DIMENSION_SIGNALS[dimension]
    picked = [
        ev
        for ev in evidence
        if any(k in ev.signal.lower() for k in keywords)
    ]
    # Stable, strongest-first ordering for deterministic output.
    picked.sort(key=lambda ev: (-ev.strength, ev.turn))
    return tuple(picked)


def _confidence(chat: Chat, bundle: FeatureBundle) -> float:
    return confidence_from_features(
        n_messages=chat.n_messages,
        skipped_ratio=_skipped_ratio(chat),
        has_timestamps=_has_timestamps(bundle),
    )


def score(chat: Chat, bundle: FeatureBundle) -> Scorecard:
    """Build the full scorecard for one chat and its feature bundle."""
    values = bundle.values
    confidence = _confidence(chat, bundle)

    scores: dict[Dimension, Score] = {}
    for dimension, func in _DIM_FUNCS.items():
        continuous, rationale = func(values)
        scores[dimension] = Score(
            dimension=dimension,
            value=bucket(continuous),
            raw=continuous,
            confidence=confidence,
            rationale=rationale,
            evidence=_evidence_for(dimension, bundle.evidence),
        )
    return Scorecard(scores=scores)


# --------------------------------------------------------------------------- #
# Theory mapping
# --------------------------------------------------------------------------- #


def _avg(*xs: float) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _clamp_int(x: float) -> int:
    return max(0, min(5, round(x)))


def _feature(values: dict[str, float], key: str, default: float = 0.0) -> float:
    v = values.get(key, default)
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    if f != f:
        return default
    return f


def map_theory(scorecard: Scorecard, values: dict[str, float]) -> TheoryMapping:
    """Derive Sternberg + social-exchange axes from scores and features.

    * ``intimacy`` — emotional reciprocity plus disclosure depth.
    * ``passion`` — boundary crossing plus a small flirt-volume nudge.
    * ``commitment`` — real-world progression plus mutual initiative.
    * ``reciprocity`` — mutual initiative and emotional reciprocity, inverted
      with exchange imbalance risk.
    * ``asymmetry`` — exchange imbalance risk, amplified by support asymmetry.
    * ``extraction_risk`` — exchange imbalance risk with an extraction nudge.
    """
    init = scorecard.value(Dimension.MUTUAL_INITIATIVE)
    recip = scorecard.value(Dimension.EMOTIONAL_RECIPROCITY)
    prog = scorecard.value(Dimension.REAL_WORLD_PROGRESSION)
    boundary = scorecard.value(Dimension.BOUNDARY_CROSSING)
    risk = scorecard.value(Dimension.EXCHANGE_IMBALANCE_RISK)

    disclosure_balance = _clamp_int(_feature(values, KEYS.DISCLOSURE_BALANCE) * 5.0)
    flirt_volume = _feature(values, KEYS.FLIRT_A) + _feature(values, KEYS.FLIRT_B)
    flirt_nudge = 1 if flirt_volume >= 2 else 0
    extraction = _feature(values, KEYS.EXTRACTION, 0.5)
    extraction_nudge = 1 if extraction >= 0.65 else 0
    support_asym_nudge = 1 if _feature(values, KEYS.SUPPORT_BALANCE, 1.0) <= 0.4 else 0

    intimacy = _clamp_int(_avg(recip, disclosure_balance) * 1.0)
    passion = _clamp_int(min(5.0, boundary + flirt_nudge))
    commitment = _clamp_int(_avg(prog, _avg(init, prog)))
    reciprocity = _clamp_int(max(0.0, _avg(init, recip) - risk * 0.4))
    asymmetry = _clamp_int(min(5.0, risk + support_asym_nudge * 0.5))
    extraction_risk = _clamp_int(min(5.0, risk + extraction_nudge * 0.5))

    narrative = (
        f"从三角理论看，亲密 {intimacy}/5、激情 {passion}/5、承诺 {commitment}/5："
        f"情绪支持对等度为 {recip}/5，边界跨越度为 {boundary}/5，"
        f"现实推进度为 {prog}/5。从交换理论看，互惠 {reciprocity}/5、"
        f"不对称 {asymmetry}/5、被索取风险 {extraction_risk}/5，"
        f"交换失衡风险评分为 {risk}/5。"
        "以上均为基于规则的启发式估计，只描述可观察的互动模式，不构成对关系性质的确定判断。"
    )

    return TheoryMapping(
        intimacy=intimacy,
        passion=passion,
        commitment=commitment,
        reciprocity=reciprocity,
        asymmetry=asymmetry,
        extraction_risk=extraction_risk,
        narrative=narrative,
    )
