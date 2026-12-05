"""Concrete deterministic feature extractors.

Every extractor is a pure function of a :class:`~era.schema.Chat`: no I/O, no
clock access, no randomness. They never raise on odd-but-valid input (empty
chat, one turn, missing timestamps); they degrade to zeros and record a note.

Each extractor emits exactly the feature keys declared in
:class:`era.config.FeatureKeys` plus 1-3 :class:`~era.schema.Evidence` objects
pointing at the strongest instance of the signal it measured.
"""

from __future__ import annotations

import statistics

from era.config import KEYS, LEARNING_TERMS, LEXICONS, WORK_TERMS
from era.features.base import FeatureBundle, is_question
from era.schema import Chat, Evidence, Message, Speaker

# A message that follows a gap of at least this many seconds opens a new burst.
BURST_GAP_SECONDS = 30 * 60
# A reply taking longer than this counts as a long silence ("ghosting").
LONG_SILENCE_HOURS = 12.0
# Latency ratio is capped so a single missing base cannot dominate scores.
MAX_LATENCY_HOURS = 24.0
# Short confirmations that count as fulfilling a nearby request.
ACK_TERMS = ("好", "收到", "没问题", "发你", "ok", "sure", "thanks", "可以", "行")
# A confirmation must stay short to avoid matching substantive replies.
ACK_MAX_LEN = 30


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #


def _ratio_balance(a: float, b: float) -> float:
    """Balance of two *rates* in ``[0, 1]``; 0 when either side is missing.

    Used when ``a`` and ``b`` are already normalised rates (e.g. questions per
    message), so a 1.0-vs-0.0 split is a genuine asymmetry, not a small-sample
    artifact. No smoothing here on purpose.
    """
    if a <= 0 or b <= 0:
        return 0.0
    return min(a, b) / max(a, b)


def _balance(a: float, b: float, *, k: float = 1.0) -> float:
    """Smoothed balance of two raw *counts* in ``[0, 1]``.

    Naive ``min/max`` is pathologically unstable at low counts: one support
    event on one side and zero on the other reads as 0% reciprocity, which then
    cascades into a false "one-sided" verdict. A small Laplace prior (``k``)
    shrinks tiny samples toward the middle:

        1 vs 0   -> 0.50      (one event: weak evidence of imbalance)
        3 vs 0   -> 0.25
        10 vs 1  -> 0.18      (now genuinely skewed)
        5 vs 5   -> 1.00

    Use this for event counts; use :func:`_ratio_balance` for rates.
    """
    a = max(a, 0.0)
    b = max(b, 0.0)
    if a <= 0.0 and b <= 0.0:
        return 0.0
    hi = max(a, b) + k
    lo = min(a, b) + k
    return lo / hi if hi > 0 else 0.0


def _median(values: list[float]) -> float:
    return float(statistics.median(values)) if values else 0.0


def _terms(name: str) -> tuple[str, ...]:
    return LEXICONS[name].terms


def _contains(text: str, terms: tuple[str, ...]) -> bool:
    low = text.lower()
    return any(t.lower() in low for t in terms)


def _count(msgs: tuple[Message, ...] | list[Message], terms: tuple[str, ...]) -> int:
    return sum(1 for m in msgs if _contains(m.text, terms))


def _first_hit(
    msgs: tuple[Message, ...] | list[Message], terms: tuple[str, ...]
) -> Message | None:
    for m in msgs:
        if _contains(m.text, terms):
            return m
    return None


def _speaker_count(chat: Chat, speaker: Speaker, terms: tuple[str, ...]) -> int:
    return _count(chat.by_speaker(speaker), terms)


def _evidence(
    msg: Message, signal: str, why: str, strength: float = 1.0
) -> Evidence | None:
    quote = msg.text.strip()[:500]
    if not quote:
        return None
    return Evidence(
        turn=msg.turn,
        ts=msg.ts,
        speaker=msg.speaker,
        quote=quote,
        why=why.strip()[:200] or "signal",
        signal=signal,
        strength=max(0.0, min(1.0, strength)),
    )


def _burst_initiatives(chat: Chat) -> list[Message]:
    """Turns that open a session/burst.

    The first message opens the transcript. Every later message opens a new
    burst when its gap from the previous timestamped message is at least
    ``BURST_GAP_SECONDS``. When timestamps are missing the gap is unknowable,
    so only the first turn counts.
    """
    out: list[Message] = []
    prev: Message | None = None
    for m in chat.messages:
        opens = (
            prev is None
            or (
                m.ts is not None
                and prev.ts is not None
                and (m.ts - prev.ts).total_seconds() >= BURST_GAP_SECONDS
            )
        )
        if opens:
            out.append(m)
        prev = m
    return out


def _slope(xs: list[float], ys: list[float]) -> float:
    """Least-squares slope of y on x; 0 when x has no variance."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / den


def _latency_pairs(chat: Chat) -> list[tuple[Speaker, float, Message]]:
    """(responder, hours, message) for each speaker switch with timestamps."""
    pairs: list[tuple[Speaker, float, Message]] = []
    msgs = chat.messages
    for i in range(1, len(msgs)):
        prev, cur = msgs[i - 1], msgs[i]
        if prev.speaker is cur.speaker:
            continue
        if prev.speaker not in (Speaker.A, Speaker.B):
            continue
        if cur.speaker not in (Speaker.A, Speaker.B):
            continue
        if prev.ts is None or cur.ts is None:
            continue
        hours = (cur.ts - prev.ts).total_seconds() / 3600.0
        pairs.append((cur.speaker, max(0.0, hours), cur))
    return pairs


def _is_short_ack(text: str) -> bool:
    stripped = text.strip().lower()
    if len(stripped) > ACK_MAX_LEN:
        return False
    return any(t in stripped for t in ACK_TERMS)


# --------------------------------------------------------------------------- #
# Extractors
# --------------------------------------------------------------------------- #


class StructuralExtractor:
    """Volume and message-length structure."""

    name = "structural"

    def extract(self, chat: Chat) -> FeatureBundle:
        n = chat.n_messages
        a_msgs = chat.by_speaker(Speaker.A)
        b_msgs = chat.by_speaker(Speaker.B)
        n_a, n_b = len(a_msgs), len(b_msgs)

        values = {
            KEYS.N_MESSAGES: float(n),
            KEYS.N_A: float(n_a),
            KEYS.N_B: float(n_b),
            KEYS.BALANCE: _balance(n_a, n_b),
            KEYS.MEDIAN_LEN_A: _median([float(len(m.text)) for m in a_msgs]),
            KEYS.MEDIAN_LEN_B: _median([float(len(m.text)) for m in b_msgs]),
        }

        evidence: list[Evidence] = []
        longest = max(chat.messages, key=lambda m: len(m.text), default=None)
        if longest is not None:
            ev = _evidence(
                longest,
                KEYS.N_MESSAGES,
                f"longest turn ({len(longest.text)} chars) drives length features",
                strength=0.5,
            )
            if ev is not None:
                evidence.append(ev)

        notes: list[str] = []
        if n == 0:
            notes.append("empty chat: structure zeroed")
        return FeatureBundle(values=values, evidence=evidence, notes=notes)


class InitiativeExtractor:
    """Who opens conversations, and who asks questions back."""

    name = "initiative"

    def extract(self, chat: Chat) -> FeatureBundle:
        inits = _burst_initiatives(chat)
        init_a = sum(1 for m in inits if m.speaker is Speaker.A)
        init_b = sum(1 for m in inits if m.speaker is Speaker.B)

        a_msgs = chat.by_speaker(Speaker.A)
        b_msgs = chat.by_speaker(Speaker.B)
        q_a = sum(1 for m in a_msgs if is_question(m.text))
        q_b = sum(1 for m in b_msgs if is_question(m.text))
        follow_a = q_a / len(a_msgs) if a_msgs else 0.0
        follow_b = q_b / len(b_msgs) if b_msgs else 0.0

        values = {
            KEYS.INIT_A: float(init_a),
            KEYS.INIT_B: float(init_b),
            KEYS.INIT_BALANCE: _balance(init_a, init_b),
            KEYS.FOLLOWUP_A: follow_a,
            KEYS.FOLLOWUP_B: follow_b,
            KEYS.FOLLOWUP_BALANCE: _ratio_balance(follow_a, follow_b),
        }

        evidence: list[Evidence] = []
        for speaker, key in ((Speaker.A, KEYS.INIT_A), (Speaker.B, KEYS.INIT_B)):
            first = next((m for m in inits if m.speaker is speaker), None)
            if first is not None:
                ev = _evidence(first, key, "opens a conversation burst")
                if ev is not None:
                    evidence.append(ev)
        evidence = evidence[:3]

        notes: list[str] = []
        if chat.span is None and chat.n_messages > 1:
            notes.append("no timestamps: only the first turn counted as an initiative")
        return FeatureBundle(values=values, evidence=evidence, notes=notes)


class AffectExtractor:
    """Positive tone, self-disclosure, praise, and emotional support given."""

    name = "affect"

    def extract(self, chat: Chat) -> FeatureBundle:
        a_msgs = chat.by_speaker(Speaker.A)
        b_msgs = chat.by_speaker(Speaker.B)

        pos_a = _count(a_msgs, _terms("positive"))
        pos_b = _count(b_msgs, _terms("positive"))
        disc_a = _count(a_msgs, _terms("disclosure"))
        disc_b = _count(b_msgs, _terms("disclosure"))
        praise_a = _count(a_msgs, _terms("praise"))
        praise_b = _count(b_msgs, _terms("praise"))
        sup_a = _count(a_msgs, _terms("support"))
        sup_b = _count(b_msgs, _terms("support"))

        values = {
            KEYS.POSITIVE_A: float(pos_a),
            KEYS.POSITIVE_B: float(pos_b),
            KEYS.POSITIVE_BALANCE: _balance(pos_a, pos_b),
            KEYS.SUPPORT_GIVEN_A: float(sup_a),
            KEYS.SUPPORT_GIVEN_B: float(sup_b),
            KEYS.SUPPORT_BALANCE: _balance(sup_a, sup_b),
            KEYS.DISCLOSURE_A: float(disc_a),
            KEYS.DISCLOSURE_B: float(disc_b),
            KEYS.DISCLOSURE_BALANCE: _balance(disc_a, disc_b),
            KEYS.PRAISE_A: float(praise_a),
            KEYS.PRAISE_B: float(praise_b),
        }

        evidence: list[Evidence] = []
        for speaker, key in ((Speaker.A, KEYS.PRAISE_A), (Speaker.B, KEYS.PRAISE_B)):
            hit = _first_hit(chat.by_speaker(speaker), _terms("praise"))
            if hit is not None:
                ev = _evidence(hit, key, "explicit admiration/praise")
                if ev is not None:
                    evidence.append(ev)
        sup_hit = _first_hit(
            tuple(a_msgs) + tuple(b_msgs), _terms("support")
        )
        if sup_hit is not None:
            key = KEYS.SUPPORT_GIVEN_A if sup_hit.speaker is Speaker.A else KEYS.SUPPORT_GIVEN_B
            ev = _evidence(sup_hit, key, "emotional support offered")
            if ev is not None:
                evidence.append(ev)
        evidence = evidence[:3]

        return FeatureBundle(values=values, evidence=evidence)


class BoundaryExtractor:
    """Real-world escalation, flirtation, exclusivity, and distancing cues."""

    name = "boundary"

    def extract(self, chat: Chat) -> FeatureBundle:
        a_msgs = chat.by_speaker(Speaker.A)
        b_msgs = chat.by_speaker(Speaker.B)

        invite_a = _count(a_msgs, _terms("invite"))
        invite_b = _count(b_msgs, _terms("invite"))
        real_world = _count(chat.messages, _terms("real_world"))
        flirt_a = _count(a_msgs, _terms("flirt"))
        flirt_b = _count(b_msgs, _terms("flirt"))
        exclusivity = _count(chat.messages, _terms("exclusivity"))
        distancing = _count(chat.messages, _terms("distancing"))
        learning = _count(chat.messages, LEARNING_TERMS)
        work = _count(chat.messages, WORK_TERMS)

        values = {
            KEYS.INVITE_A: float(invite_a),
            KEYS.INVITE_B: float(invite_b),
            KEYS.INVITE_TOTAL: float(invite_a + invite_b),
            KEYS.REAL_WORLD_CUES: float(real_world),
            KEYS.FLIRT_A: float(flirt_a),
            KEYS.FLIRT_B: float(flirt_b),
            KEYS.FLIRT_BALANCE: _balance(flirt_a, flirt_b),
            KEYS.EXCLUSIVITY: float(exclusivity),
            KEYS.DISTANCING: float(distancing),
            KEYS.LEARNING_CUES: float(learning),
            KEYS.WORK_CUES: float(work),
        }

        evidence: list[Evidence] = []
        for speaker, key in ((Speaker.A, KEYS.INVITE_A), (Speaker.B, KEYS.INVITE_B)):
            hit = _first_hit(chat.by_speaker(speaker), _terms("invite"))
            if hit is not None:
                ev = _evidence(hit, key, "invitation / real-world meetup overture")
                if ev is not None:
                    evidence.append(ev)
        excl_hit = _first_hit(chat.messages, _terms("exclusivity"))
        if excl_hit is not None:
            ev = _evidence(excl_hit, KEYS.EXCLUSIVITY, "exclusivity cue ('only you')")
            if ev is not None:
                evidence.append(ev)
        evidence = evidence[:3]

        return FeatureBundle(values=values, evidence=evidence)


class ExchangeExtractor:
    """Requests made, requests fulfilled, and the resulting extraction index.

    ``extraction_index`` combines two asymmetric signals from A's perspective::

        req_asym = (requests_a - requests_b) / (requests_a + requests_b)
        ful_asym = (task_fulfil_b - task_fulfil_a) / (task_fulfil_a + task_fulfil_b)
        score    = 0.5 * (req_asym + ful_asym)          # in [-1, 1]
        index    = clip((score + 1) / 2, 0, 1)          # 0.5 neutral, >0.5 A extracts

    Missing denominators yield 0 for that term. Swapping A and B mirrors the
    index around 0.5, so the measure is perspective-symmetric.
    """

    name = "exchange"

    def _fulfilments(self, chat: Chat, requester: Speaker, responder: Speaker) -> int:
        msgs = chat.messages
        total = 0
        for i, m in enumerate(msgs):
            if m.speaker is not requester or not _contains(m.text, _terms("request")):
                continue
            window = msgs[i + 1 : i + 3]  # lookahead of 2 turns
            for reply in window:
                if reply.speaker is responder and _is_short_ack(reply.text):
                    total += 1
                    break
        return total

    def extract(self, chat: Chat) -> FeatureBundle:
        req_a = _speaker_count(chat, Speaker.A, _terms("request"))
        req_b = _speaker_count(chat, Speaker.B, _terms("request"))
        fulfil_a = self._fulfilments(chat, requester=Speaker.B, responder=Speaker.A)
        fulfil_b = self._fulfilments(chat, requester=Speaker.A, responder=Speaker.B)

        req_total = req_a + req_b
        ful_total = fulfil_a + fulfil_b
        req_asym = (req_a - req_b) / req_total if req_total else 0.0
        ful_asym = (fulfil_b - fulfil_a) / ful_total if ful_total else 0.0
        score = 0.5 * (req_asym + ful_asym)
        extraction = min(1.0, max(0.0, (score + 1.0) / 2.0))

        values = {
            KEYS.REQUEST_A: float(req_a),
            KEYS.REQUEST_B: float(req_b),
            KEYS.TASK_FULFILL_A: float(fulfil_a),
            KEYS.TASK_FULFIL_B: float(fulfil_b),
            KEYS.EXTRACTION: extraction,
        }

        evidence: list[Evidence] = []
        for speaker, key in ((Speaker.A, KEYS.REQUEST_A), (Speaker.B, KEYS.REQUEST_B)):
            hit = _first_hit(chat.by_speaker(speaker), _terms("request"))
            if hit is not None:
                ev = _evidence(hit, key, "asks the other party for something")
                if ev is not None:
                    evidence.append(ev)
        evidence = evidence[:3]

        return FeatureBundle(values=values, evidence=evidence)


class TemporalExtractor:
    """Initiative trend over time, response latency, and long silences."""

    name = "temporal"

    def _initiative_trend(self, chat: Chat) -> tuple[float, bool]:
        n = chat.n_messages
        if n < 3:
            return 0.0, False
        init_turns = {m.turn for m in _burst_initiatives(chat)}
        bounds = (0, n // 3, (2 * n) // 3, n)
        xs: list[float] = []
        ys: list[float] = []
        for k in range(3):
            start, end = bounds[k], bounds[k + 1]
            if start >= end:
                continue
            seg = chat.messages[start:end]
            opens = [m for m in seg if m.turn in init_turns]
            if not opens:
                continue
            share = sum(1 for m in opens if m.speaker is Speaker.A) / len(opens)
            xs.append(float(k))
            ys.append(share)
        if len(xs) < 2:
            return 0.0, False
        return _slope(xs, ys), True

    def extract(self, chat: Chat) -> FeatureBundle:
        trend, trend_ok = self._initiative_trend(chat)

        lat_a: list[float] = []
        lat_b: list[float] = []
        ev_pairs: list[tuple[Speaker, float, Message]] = []
        for responder, hours, msg in _latency_pairs(chat):
            if responder is Speaker.A:
                lat_a.append(hours)
            else:
                lat_b.append(hours)
            ev_pairs.append((responder, hours, msg))

        med_a = _median(lat_a)
        med_b = _median(lat_b)
        if med_b > 0:
            ratio = med_a / med_b
        elif med_a > 0:
            ratio = MAX_LATENCY_HOURS
        else:
            ratio = 0.0
        ratio = min(max(ratio, 0.0), MAX_LATENCY_HOURS)

        ghost_a = sum(1 for h in lat_a if h > LONG_SILENCE_HOURS)
        ghost_b = sum(1 for h in lat_b if h > LONG_SILENCE_HOURS)

        values = {
            KEYS.INIT_TREND: trend,
            KEYS.RESPONSE_LATENCY_A: med_a,
            KEYS.RESPONSE_LATENCY_B: med_b,
            KEYS.LATENCY_RATIO: ratio,
            KEYS.GHOSTING_A: float(ghost_a),
            KEYS.GHOSTING_B: float(ghost_b),
        }

        evidence: list[Evidence] = []
        if ev_pairs:
            responder, hours, msg = max(ev_pairs, key=lambda t: t[1])
            key = (
                KEYS.RESPONSE_LATENCY_A
                if responder is Speaker.A
                else KEYS.RESPONSE_LATENCY_B
            )
            ev = _evidence(
                msg, key, f"longest reply gap ({hours:.1f}h) attributed to {responder.value}"
            )
            if ev is not None:
                evidence.append(ev)

        notes: list[str] = []
        if chat.span is None:
            notes.append("no timestamps: latency features zeroed")
        elif not ev_pairs and chat.n_messages > 1:
            notes.append("no speaker switches with timestamps: latency features zeroed")
        if not trend_ok:
            notes.append("insufficient initiative buckets: initiative_trend=0")

        return FeatureBundle(values=values, evidence=evidence, notes=notes)
