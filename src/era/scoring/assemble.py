"""Assemble the final :class:`~era.schema.Assessment` artifact.

This is the deterministic end of the pipeline: it runs the scorer, maps theory,
assigns the label and modifiers, and composes the human-facing fields (verdict,
risk note, recommended actions, caveats) from a small, fixed vocabulary.
"""



from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any, Literal

from era.config import KEYS
from era.features.base import FeatureBundle
from era.schema import (
    Assessment,
    Chat,
    Dimension,
    Evidence,
    FeatureSummary,
    Modifier,
    RelationshipLabel,
)
from era.scoring.rules import assign_label
from era.scoring.scorer import map_theory, score

# The full allowed action vocabulary. Anything else is a bug, so we assert.
ACTION_OBSERVE = "继续观察"
ACTION_REDUCE_INVESTMENT = "降低情绪投入"
ACTION_TEST_INVITE = "用一次轻邀约测试现实推进"
ACTION_DONT_MISTAKE_PRAISE = "不要把欣赏误判成承诺"

ALLOWED_ACTIONS: tuple[str, ...] = (
    ACTION_OBSERVE,
    ACTION_REDUCE_INVESTMENT,
    ACTION_TEST_INVITE,
    ACTION_DONT_MISTAKE_PRAISE,
)

# Label -> short verdict clause.
_LABEL_CLAUSE: dict[RelationshipLabel, str] = {
    RelationshipLabel.LEARNING_PARTNER: "这段关系当前更像高信任的学习搭子",
    RelationshipLabel.HIGH_TRUST_FRIEND: "这段关系当前更像高信任朋友",
    RelationshipLabel.POLITE_COOPERATION: "这段关系当前更像礼貌合作",
    RelationshipLabel.ONE_SIDED_SUPPORT: "这段关系当前呈现单向情绪承接",
    RelationshipLabel.AMBIGUOUS_FLIRTATION: "这段关系当前更像模糊暧昧",
    RelationshipLabel.CLEAR_ESCALATION: "这段关系当前呈现明显推进",
}

_LABEL_ACTION: dict[RelationshipLabel, str] = {
    RelationshipLabel.LEARNING_PARTNER: ACTION_OBSERVE,
    RelationshipLabel.HIGH_TRUST_FRIEND: ACTION_OBSERVE,
    RelationshipLabel.POLITE_COOPERATION: ACTION_OBSERVE,
    RelationshipLabel.ONE_SIDED_SUPPORT: ACTION_REDUCE_INVESTMENT,
    RelationshipLabel.AMBIGUOUS_FLIRTATION: ACTION_TEST_INVITE,
    RelationshipLabel.CLEAR_ESCALATION: ACTION_OBSERVE,
}

MIN_MESSAGES_CAVEAT = 20
MIN_MESSAGES_ABSOLUTE = 4


def _feature(values: dict[str, float], key: str, default: float = 0.0) -> float:
    v = values.get(key, default)
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    if f != f:
        return default
    return f


def _top_evidence(evidence: tuple[Evidence, ...]) -> Evidence | None:
    """Pick the single strongest, earliest evidence turn for the verdict."""
    if not evidence:
        return None
    return max(evidence, key=lambda ev: (ev.strength, -ev.turn))


def _verdict(
    label: RelationshipLabel,
    modifiers: list[Modifier],
    top: Evidence | None,
) -> str:
    clause = _LABEL_CLAUSE[label]
    if label is RelationshipLabel.CLEAR_ESCALATION:
        text = f"{clause}。"
    else:
        text = f"{clause}，尚未进入明确恋爱推进阶段。"
    if modifiers:
        names = "、".join(m.value for m in modifiers)
        text = text.rstrip("。") + f"（副标签：{names}）。"
    if top is not None:
        quote = top.quote if len(top.quote) <= 40 else top.quote[:39] + "…"
        text = text.rstrip("。") + f" 关键证据之一：第 {top.turn} 轮「{quote}」。"
    return text


def _recommended_actions(
    label: RelationshipLabel,
    modifiers: list[Modifier],
    risk: int,
    progression: int,
) -> tuple[str, ...]:
    """Select at most three actions from :data:`ALLOWED_ACTIONS`, in priority order."""
    actions: list[str] = []

    def add(action: str) -> None:
        if action not in actions and len(actions) < 3:
            actions.append(action)

    add(_LABEL_ACTION[label])
    if risk >= 3:
        add(ACTION_REDUCE_INVESTMENT)
    if Modifier.HIGH_ADMIRATION in modifiers:
        add(ACTION_DONT_MISTAKE_PRAISE)
    if label is RelationshipLabel.AMBIGUOUS_FLIRTATION or (progression <= 2 and risk < 3):
        add(ACTION_TEST_INVITE)
    add(ACTION_OBSERVE)

    assert all(a in ALLOWED_ACTIONS for a in actions)
    return tuple(actions[:3])


def _risk_note(risk: int, values: dict[str, float]) -> str | None:
    if risk < 3:
        return None
    support_balance = _feature(values, KEYS.SUPPORT_BALANCE, 1.0)
    extraction = _feature(values, KEYS.EXTRACTION, 0.5)
    return (
        f"交换失衡风险为 {risk}/5：情绪支持对等度为 {support_balance:.2f}，"
        f"索取指数为 {extraction:.2f}（0.5 为中性）。"
        "存在一方持续承接另一方情绪或资源的迹象，建议下调投入并观察对等性是否恢复。"
    )


def _caveats(chat: Chat, bundle: FeatureBundle) -> tuple[str, ...]:
    notes: list[str] = []
    if chat.n_messages < MIN_MESSAGES_ABSOLUTE:
        notes.append(f"转录仅 {chat.n_messages} 条消息，样本量过小，结论仅供粗看。")
    elif chat.n_messages < MIN_MESSAGES_CAVEAT:
        notes.append(
            f"转录共 {chat.n_messages} 条消息（建议不少于 {MIN_MESSAGES_CAVEAT} 条），置信度受限。"
        )
    if chat.report is not None and chat.report.skipped_ratio > 0.1:
        notes.append(f"解析时跳过了 {chat.report.skipped_ratio:.0%} 的行，可能缺失上下文。")
    if not any(ev.ts is not None for ev in bundle.evidence):
        notes.append("缺少时间戳，无法评估回复节奏与趋势。")
    notes.extend(f"特征注记：{n}" for n in bundle.notes if n)
    return tuple(notes)


def assemble_assessment(
    chat: Chat,
    bundle: FeatureBundle,
    *,
    source: str = "",
    method: Literal["deterministic", "hybrid", "llm"] = "deterministic",
    modifiers_hint: Mapping[str, Any] | None = None,
) -> Assessment:
    """Compose the full :class:`~era.schema.Assessment` for one chat.

    ``modifiers_hint`` lets callers inject praise/invite/request flags used by
    the modifier rules; when omitted, the hints are derived from the feature
    bundle so the deterministic path stays self-contained.
    """
    scorecard = score(chat, bundle)
    values = bundle.values
    theory = map_theory(scorecard, values)

    hint: dict[str, Any] = dict(modifiers_hint or {})
    hint.setdefault("praise", _feature(values, KEYS.PRAISE_A) + _feature(values, KEYS.PRAISE_B))
    hint.setdefault(
        "invite_both_sides",
        _feature(values, KEYS.INVITE_A) > 0 and _feature(values, KEYS.INVITE_B) > 0,
    )
    hint.setdefault(
        "request_both_sides",
        _feature(values, KEYS.REQUEST_A) > 0 and _feature(values, KEYS.REQUEST_B) > 0,
    )
    # Raw features let the rule tree guard branches (e.g. task-only asymmetry is
    # not emotional extraction). Private key so modifier rules ignore it.
    hint.setdefault("_context", dict(values))

    int_scores = {d: sc.value for d, sc in scorecard.scores.items()}
    label, modifiers = assign_label(int_scores, hint)

    risk = int_scores[Dimension.EXCHANGE_IMBALANCE_RISK]
    progression = int_scores[Dimension.REAL_WORLD_PROGRESSION]

    evidence_pool: list[Evidence] = []
    seen: set[tuple[int, str]] = set()
    for sc in scorecard.scores.values():
        for ev in sc.evidence:
            key = (ev.turn, ev.signal)
            if key not in seen:
                seen.add(key)
                evidence_pool.append(ev)
    evidence_pool.sort(key=lambda ev: (ev.turn, ev.signal))
    evidence_tuple = tuple(evidence_pool)

    return Assessment(
        source=source,
        generated_at=datetime.now(),
        verdict=_verdict(label, modifiers, _top_evidence(evidence_tuple)),
        label=label,
        modifiers=tuple(modifiers),
        overall_confidence=scorecard.mean_confidence(),
        scorecard=scorecard,
        theory=theory,
        features=FeatureSummary(values=dict(values), notes=tuple(bundle.notes)),
        evidence=evidence_tuple,
        risk_note=_risk_note(risk, values),
        recommended_actions=_recommended_actions(label, modifiers, risk, progression),
        method=method,
        caveats=_caveats(chat, bundle),
    )
