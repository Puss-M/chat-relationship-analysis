"""Per-dimension continuous scoring functions.

Each function reads a flat feature ``values`` dict (keyed by
:class:`era.config.FeatureKeys`) and returns ``(continuous, rationale)`` where
``continuous`` is a ``0..1`` signal. Higher is not always better: for
``EXCHANGE_IMBALANCE_RISK`` the continuous value represents *risk*, matching the
rubric where 5 means severe extraction.

The functions are pure and deterministic. They never raise on missing keys —
absent features default to a neutral ``0.0`` and the rationale says so.
"""



from __future__ import annotations

from era.config import KEYS


def _get(values: dict[str, float], key: str, default: float = 0.0) -> float:
    """Read a feature, coercing non-finite values to ``default``."""
    v = values.get(key, default)
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    if f != f or f in (float("inf"), float("-inf")):
        return default
    return f


def _clamp01(x: float) -> float:
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x


def _weights(rationale: str, parts: tuple[tuple[str, float, float], ...]) -> str:
    """Render ``name=value(weight)`` fragments for a rationale string."""
    body = ", ".join(f"{name}={val:.2f}*{w:.2f}" for name, val, w in parts)
    return f"{rationale}: {body}"


# --------------------------------------------------------------------------- #
# Dimension functions
# --------------------------------------------------------------------------- #


def mutual_initiative(values: dict[str, float]) -> tuple[float, str]:
    """Blend initiation balance, follow-up balance, and raw volume balance.

    Weighted average: ``INIT_BALANCE*0.45 + FOLLOWUP_BALANCE*0.35 + BALANCE*0.20``.
    A mild presence gate scales the score down when almost no initiative exists
    at all, so two silent parties are not rewarded for perfect balance.
    """
    init = _clamp01(_get(values, KEYS.INIT_BALANCE))
    follow = _clamp01(_get(values, KEYS.FOLLOWUP_BALANCE))
    volume = _clamp01(_get(values, KEYS.BALANCE))
    init_volume = _get(values, KEYS.INIT_A) + _get(values, KEYS.INIT_B)

    blended = init * 0.45 + follow * 0.35 + volume * 0.20
    # Presence gate: saturates once there are >= 4 openings total.
    presence = _clamp01(init_volume / 4.0)
    gate = 0.60 + 0.40 * presence
    continuous = _clamp01(blended * gate)

    parts = (
        (KEYS.INIT_BALANCE, init, 0.45),
        (KEYS.FOLLOWUP_BALANCE, follow, 0.35),
        (KEYS.BALANCE, volume, 0.20),
    )
    rationale = _weights(
        f"主动性由发起对等、追问对等与发言量对等加权，共 {init_volume:.0f} 次主动发起(门控 {gate:.2f})",
        parts,
    )
    return continuous, rationale


def emotional_reciprocity(values: dict[str, float]) -> tuple[float, str]:
    """Blend support, disclosure, and positive-affect balance.

    Weighted average: ``SUPPORT_BALANCE*0.45 + DISCLOSURE_BALANCE*0.35 +
    POSITIVE_BALANCE*0.20``, damped by how much support actually exists so a
    chat with zero support events does not read as perfectly reciprocal.
    """
    support = _clamp01(_get(values, KEYS.SUPPORT_BALANCE))
    disclosure = _clamp01(_get(values, KEYS.DISCLOSURE_BALANCE))
    positive = _clamp01(_get(values, KEYS.POSITIVE_BALANCE))
    support_volume = _get(values, KEYS.SUPPORT_GIVEN_A) + _get(values, KEYS.SUPPORT_GIVEN_B)
    disclosure_volume = _get(values, KEYS.DISCLOSURE_A) + _get(values, KEYS.DISCLOSURE_B)

    # Missing data is not bad data. A transcript with no emotional exchange at
    # all (e.g. a pure work chat) must not read as maximally one-sided.
    if support_volume <= 0.0 and disclosure_volume <= 0.0:
        return 0.35, "无情绪交换内容（既无支持也无自我暴露），情感对等度按中性偏低处理"

    blended = support * 0.45 + disclosure * 0.35 + positive * 0.20
    # Presence: a single explicit support turn carries half credit; four
    # support turns saturate.
    presence = _clamp01(support_volume / 4.0)
    gate = 0.55 + 0.45 * presence
    continuous = _clamp01(blended * gate)

    parts = (
        (KEYS.SUPPORT_BALANCE, support, 0.45),
        (KEYS.DISCLOSURE_BALANCE, disclosure, 0.35),
        (KEYS.POSITIVE_BALANCE, positive, 0.20),
    )
    rationale = _weights(
        f"情绪对等由支持/自我暴露/正向情绪对等加权，共 {support_volume:.0f} 次支持(门控 {gate:.2f})",
        parts,
    )
    return continuous, rationale


def real_world_progression(values: dict[str, float]) -> tuple[float, str]:
    """Normalise offline/future-oriented movement plus a mutual-invite bonus.

    ``min(INVITE_TOTAL/6, 1)*0.55 + min(REAL_WORLD_CUES/6, 1)*0.35`` and a flat
    ``+0.10`` when both speakers issue at least one invite (mutual intent).
    """
    invites = max(_get(values, KEYS.INVITE_TOTAL), 0.0)
    cues = max(_get(values, KEYS.REAL_WORLD_CUES), 0.0)
    invite_a = _get(values, KEYS.INVITE_A)
    invite_b = _get(values, KEYS.INVITE_B)

    inv_norm = _clamp01(invites / 6.0)
    cue_norm = _clamp01(cues / 6.0)
    mutual_bonus = 0.10 if (invite_a > 0.0 and invite_b > 0.0) else 0.0

    continuous = _clamp01(inv_norm * 0.55 + cue_norm * 0.35 + mutual_bonus)
    rationale = (
        f"现实推进=邀约 {invites:.0f}次(归一 {inv_norm:.2f}*0.55) + "
        f"现实线索 {cues:.0f}次(归一 {cue_norm:.2f}*0.35) + 双向邀约奖励 {mutual_bonus:.2f}"
    )
    return continuous, rationale


def boundary_crossing(values: dict[str, float]) -> tuple[float, str]:
    """Romantic/exclusive boundary crossing, gated on mutual flirtation.

    Flirt volume is ``min((FLIRT_A+FLIRT_B)/6, 1)``; the flirt component is
    ``FLIRT_BALANCE * volume`` so one-sided flirting is damped automatically.
    Exclusivity is ``min(EXCLUSIVITY/3, 1)``. The blend
    ``flirt_component*0.55 + exclusivity*0.45`` is multiplied by two gates: a
    mutual gate ``0.55 + 0.45*FLIRT_BALANCE`` (one-sided flirt is dampened) and
    an exclusivity-presence gate ``0.70 + 0.30*min(EXCLUSIVITY/2, 1)`` (without
    any exclusive cue the dimension cannot reach the upper bands). So a high
    score genuinely requires *both* mutual flirting and exclusivity present.
    """
    flirt_a = max(_get(values, KEYS.FLIRT_A), 0.0)
    flirt_b = max(_get(values, KEYS.FLIRT_B), 0.0)
    flirt_balance = _clamp01(_get(values, KEYS.FLIRT_BALANCE))
    exclusivity = max(_get(values, KEYS.EXCLUSIVITY), 0.0)

    flirt_volume = _clamp01((flirt_a + flirt_b) / 6.0)
    flirt_component = _clamp01(flirt_balance * flirt_volume)
    # Exclusivity cues are a strong, self-standing signal: "只有你 / 就我们 / miss
    # you" crosses a boundary even from one side. Saturate at 2 cues and give the
    # exclusivity share more weight than a weak, one-sided flirt share.
    excl_norm = _clamp01(exclusivity / 2.0)

    base = flirt_component * 0.55 + excl_norm * 0.45
    # A single-sided flirt dampens the *mutual* component, but exclusive cues
    # ("只有你", "就我们俩", "miss you") are themselves boundary crossings even
    # from one side — that is precisely the "ambiguous" pattern we must catch.
    # So the mutual gate only weights the flirt share, not the exclusivity share.
    mutual_gate = 0.55 + 0.45 * flirt_balance
    flirt_share = _clamp01(flirt_component * mutual_gate)
    excl_share = excl_norm
    # Weight by which signal is actually present, so exclusivity-only chats are
    # not zeroed by an absent flirt component and vice versa.
    base = flirt_share * 0.50 + excl_share * 0.50
    # Exclusivity presence gate: without any exclusive cue the dimension rarely
    # reaches the upper ("repeated romantic/exclusive") bands.
    excl_gate = 0.70 + 0.30 * _clamp01(exclusivity / 2.0)
    continuous = _clamp01(base * excl_gate)

    rationale = (
        f"边界跨越:调情 {flirt_a + flirt_b:.0f}次*对等 {flirt_balance:.2f}"
        f"(分量 {flirt_component:.2f}*0.55,双向门控 {mutual_gate:.2f}) + "
        f"专属线索 {exclusivity:.0f}次(归一 {excl_norm:.2f}*0.45),"
        f"专属门控 {excl_gate:.2f}"
    )
    return continuous, rationale


def exchange_imbalance_risk(values: dict[str, float]) -> tuple[float, str]:
    """Estimate one-sided extraction/dependence risk (higher = more risk).

    Two components are combined with ``max``:

    * extraction deviation — ``|EXTRACTION - 0.5| * 2``, because 0.5 is the
      neutral value of the extraction index; and
    * support asymmetry — ``1 - SUPPORT_BALANCE``.

    The result is the larger of the two, so either a skewed extraction index or
    a clearly one-sided support flow is enough to raise the risk.
    """
    extraction = _clamp01(_get(values, KEYS.EXTRACTION, 0.5))
    support = _clamp01(_get(values, KEYS.SUPPORT_BALANCE))
    request_a = max(_get(values, KEYS.REQUEST_A), 0.0)
    request_b = max(_get(values, KEYS.REQUEST_B), 0.0)
    support_volume = _get(values, KEYS.SUPPORT_GIVEN_A) + _get(values, KEYS.SUPPORT_GIVEN_B)

    extraction_dev = _clamp01(abs(extraction - 0.5) * 2.0)
    # Support asymmetry only counts as evidence when there IS emotional
    # exchange. Zero support events means "no data", not "one-sided".
    support_asym = _clamp01(1.0 - support) if support_volume > 0 else 0.0
    # Mild extra credit when one side makes clearly more requests of the other.
    request_total = request_a + request_b
    request_asym = abs(request_a - request_b) / request_total if request_total > 0 else 0.0

    risk = max(extraction_dev, support_asym * 0.85 + request_asym * 0.15)

    # Small-sample shrinkage. A ratio-based extraction index can hit an extreme
    # from a single request, which is not evidence of an extraction *pattern*.
    # Shrink toward the neutral 0.5 in proportion to how little exchange
    # activity backs the signal (each side of the exchange needs a few events).
    # full_weight_at: total (requests + support events) at which shrinkage ends.
    exchange_events = request_total + support_volume
    full_weight_at = 4.0
    weight = _clamp01(exchange_events / full_weight_at)
    risk = risk * weight

    continuous = _clamp01(risk)
    if request_total <= 0 and support_volume <= 0 and extraction_dev < 1e-9:
        continuous = 0.0
        rationale = "无情绪交换、无资源请求、索取指数中性：判定为低失衡风险"
        return continuous, rationale
    rationale = (
        f"失衡风险=max(索取偏离 {extraction_dev:.2f}(原值 {extraction:.2f},0.5 中性), "
        f"支持不对称 {support_asym:.2f}*0.85 + 请求不对称 {request_asym:.2f}*0.15)"
        f"，小样本收缩 {weight:.2f}(交互事件 {exchange_events:.0f}/{full_weight_at:.0f})"
    )
    return continuous, rationale
