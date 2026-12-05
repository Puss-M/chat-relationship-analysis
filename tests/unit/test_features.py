"""Tests for the deterministic feature extractors and pipeline.

Transcripts are built as ``Chat`` objects directly so these tests do not depend
on the ingest layer being written in parallel.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from era.config import KEYS
from era.features.extractors import (
    AffectExtractor,
    BoundaryExtractor,
    ExchangeExtractor,
    InitiativeExtractor,
    StructuralExtractor,
    TemporalExtractor,
)
from era.features.pipeline import extract_all
from era.schema import Chat, Message, Speaker

T0 = datetime(2026, 5, 1, 10, 0, 0)


def _chat(rows: list[tuple[int, str, str]], *, gap_minutes: int = 1) -> Chat:
    """Build a Chat from (speaker_index, text, ...) rows with 1-min spacing.

    ``speaker_index``: 0 -> A, 1 -> B. Rows are ``(i, text)`` only when the
    default spacing is fine.
    """
    msgs = []
    ts = T0
    for i, (spk, text) in enumerate(rows):
        if i:
            ts = ts + timedelta(minutes=gap_minutes)
        msgs.append(
            Message(turn=i, ts=ts, speaker=Speaker.A if spk == 0 else Speaker.B, text=text)
        )
    return Chat(messages=tuple(msgs))


def _at(rows: list[tuple[int, str, datetime | None]]) -> Chat:
    """Build a Chat from explicit (speaker_index, text, ts) rows."""
    msgs = []
    for i, (spk, text, ts) in enumerate(rows):
        msgs.append(
            Message(turn=i, ts=ts, speaker=Speaker.A if spk == 0 else Speaker.B, text=text)
        )
    return Chat(messages=tuple(msgs))


# --------------------------------------------------------------------------- #
# Edge cases
# --------------------------------------------------------------------------- #


def test_empty_chat_does_not_crash():
    chat = Chat(messages=())
    bundle = extract_all(chat)
    assert bundle.values[KEYS.N_MESSAGES] == 0
    assert bundle.values[KEYS.BALANCE] == 0.0
    assert bundle.values[KEYS.EXTRACTION] == 0.5  # neutral, nothing to extract
    assert bundle.notes  # empty chat noted


def test_single_message_zeros():
    chat = _chat([(0, "hey")])
    for ex in (
        StructuralExtractor(),
        InitiativeExtractor(),
        AffectExtractor(),
        BoundaryExtractor(),
        ExchangeExtractor(),
        TemporalExtractor(),
    ):
        bundle = ex.extract(chat)  # must not raise
        assert isinstance(bundle.values, dict)
    full = extract_all(chat)
    assert full.values[KEYS.N_MESSAGES] == 1.0
    assert full.values[KEYS.N_A] == 1.0
    assert full.values[KEYS.INIT_A] == 1.0
    assert full.values[KEYS.INIT_B] == 0.0
    assert full.values[KEYS.LATENCY_RATIO] == 0.0


def test_no_timestamps_is_graceful():
    rows = [
        Message(turn=0, ts=None, speaker=Speaker.A, text="在吗"),
        Message(turn=1, ts=None, speaker=Speaker.B, text="在的"),
    ]
    chat = Chat(messages=tuple(rows))
    bundle = extract_all(chat)
    assert bundle.values[KEYS.RESPONSE_LATENCY_A] == 0.0
    assert bundle.values[KEYS.RESPONSE_LATENCY_B] == 0.0
    assert any("no timestamps" in n for n in bundle.notes)


# --------------------------------------------------------------------------- #
# Structural
# --------------------------------------------------------------------------- #


def test_structural_balance_range():
    chat = _chat([(0, "a"), (0, "b"), (0, "c"), (1, "d")])
    b = StructuralExtractor().extract(chat)
    assert b.values[KEYS.N_MESSAGES] == 4
    assert b.values[KEYS.N_A] == 3
    assert b.values[KEYS.N_B] == 1
    # Laplace-smoothed count balance: (1+1)/(3+1) = 0.5, not the raw 1/3.
    assert b.values[KEYS.BALANCE] == pytest.approx(0.5)


def test_structural_median_length():
    chat = _chat([(0, "abc"), (0, "abcdef"), (1, "ab")])
    b = StructuralExtractor().extract(chat)
    assert b.values[KEYS.MEDIAN_LEN_A] == pytest.approx(4.5)
    assert b.values[KEYS.MEDIAN_LEN_B] == pytest.approx(2.0)


# --------------------------------------------------------------------------- #
# Initiative
# --------------------------------------------------------------------------- #


def test_burst_initiatives_count_and_sum():
    # 10-min gaps stay one burst; a 60-min gap opens a new burst.
    base = T0
    rows = [
        (0, "hi", base),
        (1, "yo", base + timedelta(minutes=5)),
        (0, "again", base + timedelta(minutes=65)),  # new burst by A
        (1, "reply", base + timedelta(minutes=70)),
        (1, "later", base + timedelta(minutes=140)),  # new burst by B
    ]
    chat = _at(rows)
    b = InitiativeExtractor().extract(chat)
    assert b.values[KEYS.INIT_A] == 2.0  # first + the 65-min one
    assert b.values[KEYS.INIT_B] == 1.0
    assert b.values[KEYS.INIT_A] + b.values[KEYS.INIT_B] <= chat.n_messages
    assert 0.0 <= b.values[KEYS.INIT_BALANCE] <= 1.0
    assert b.evidence


def test_followup_question_fraction():
    chat = _chat([(0, "你好吗"), (1, "我很好"), (0, "今天怎么样")])
    b = InitiativeExtractor().extract(chat)
    assert b.values[KEYS.FOLLOWUP_A] == pytest.approx(1.0)
    assert b.values[KEYS.FOLLOWUP_B] == pytest.approx(0.0)
    assert b.values[KEYS.FOLLOWUP_BALANCE] == 0.0


# --------------------------------------------------------------------------- #
# Affect
# --------------------------------------------------------------------------- #


def test_affect_counts_and_praise_evidence():
    chat = _chat(
        [
            (0, "太好了 谢谢你"),
            (1, "哈哈 不客气"),
            (1, "你真厉害 我佩服你"),
            (0, "没事 别担心 我支持你"),
        ]
    )
    b = AffectExtractor().extract(chat)
    assert b.values[KEYS.POSITIVE_A] >= 1
    assert b.values[KEYS.POSITIVE_B] >= 1
    assert b.values[KEYS.PRAISE_B] == 1
    assert b.values[KEYS.SUPPORT_GIVEN_A] >= 1
    assert 0.0 <= b.values[KEYS.POSITIVE_BALANCE] <= 1.0
    assert any(e.signal == KEYS.PRAISE_B for e in b.evidence)


# --------------------------------------------------------------------------- #
# Boundary
# --------------------------------------------------------------------------- #


def test_boundary_invite_flirt_exclusivity():
    chat = _chat(
        [
            (0, "周末一起吃饭吗"),
            (1, "好啊 一起看电影 想你"),
            (1, "只有你我会这么说"),
            (0, "最近有点忙 改天吧"),
        ]
    )
    b = BoundaryExtractor().extract(chat)
    assert b.values[KEYS.INVITE_TOTAL] >= 2
    assert b.values[KEYS.FLIRT_B] >= 1
    assert b.values[KEYS.EXCLUSIVITY] >= 1
    assert b.values[KEYS.DISTANCING] >= 1
    signals = {e.signal for e in b.evidence}
    assert KEYS.EXCLUSIVITY in signals


# --------------------------------------------------------------------------- #
# Exchange
# --------------------------------------------------------------------------- #


def test_exchange_extraction_index_bounds_and_fulfilment():
    chat = _chat(
        [
            (0, "帮我看看这个"),
            (1, "好"),
            (0, "能不能再发一份"),
            (1, "收到"),
        ]
    )
    b = ExchangeExtractor().extract(chat)
    assert b.values[KEYS.REQUEST_A] == 2.0
    assert b.values[KEYS.REQUEST_B] == 0.0
    assert b.values[KEYS.TASK_FULFIL_B] == 2.0
    assert 0.0 <= b.values[KEYS.EXTRACTION] <= 1.0
    assert b.values[KEYS.EXTRACTION] > 0.5  # A extracts more


def test_exchange_symmetric_under_swap():
    fwd = _chat([(0, "帮我一下"), (1, "好"), (1, "你能帮我吗"), (0, "好")])
    rev = _chat([(1, "帮我一下"), (0, "好"), (0, "你能帮我吗"), (1, "好")])
    x_f = ExchangeExtractor().extract(fwd).values[KEYS.EXTRACTION]
    x_r = ExchangeExtractor().extract(rev).values[KEYS.EXTRACTION]
    assert x_f == pytest.approx(1.0 - x_r)


# --------------------------------------------------------------------------- #
# Temporal
# --------------------------------------------------------------------------- #


def test_latency_attributed_to_responder():
    base = T0
    chat = _at(
        [
            (0, "hi", base),
            (1, "hello", base + timedelta(hours=2)),  # B took 2h
            (0, "ok", base + timedelta(hours=13)),  # A took 11h
        ]
    )
    b = TemporalExtractor().extract(chat)
    assert b.values[KEYS.RESPONSE_LATENCY_B] == pytest.approx(2.0)
    assert b.values[KEYS.RESPONSE_LATENCY_A] == pytest.approx(11.0)
    assert b.values[KEYS.LATENCY_RATIO] >= 0.0
    assert b.values[KEYS.GHOSTING_A] == 0.0  # 11h is not > 12h
    assert b.evidence  # longest silence quoted


def test_ghosting_counts_long_silence():
    base = T0
    chat = _at(
        [
            (0, "hi", base),
            (1, "late reply", base + timedelta(hours=20)),
        ]
    )
    b = TemporalExtractor().extract(chat)
    assert b.values[KEYS.GHOSTING_B] == 1.0


def test_initiative_trend_slope_positive_when_a_grows():
    # Three stretches separated by >30min gaps; A opens more over time.
    base = T0
    rows = []
    t = base
    # third 0: B opens, then A replies
    rows.append((1, "b0", t))
    t += timedelta(minutes=5)
    rows.append((0, "a0", t))
    # third 1: A opens
    t += timedelta(minutes=60)
    rows.append((0, "a1", t))
    t += timedelta(minutes=5)
    rows.append((1, "b1", t))
    # third 2: A opens
    t += timedelta(minutes=60)
    rows.append((0, "a2", t))
    t += timedelta(minutes=5)
    rows.append((1, "b2", t))
    chat = _at(rows)
    b = TemporalExtractor().extract(chat)
    assert b.values[KEYS.INIT_TREND] > 0


# --------------------------------------------------------------------------- #
# Pipeline merge
# --------------------------------------------------------------------------- #


def test_extract_all_contains_all_keys():
    chat = _chat([(0, "在吗"), (1, "在的"), (0, "周末一起吃饭吗"), (1, "好啊")])
    bundle = extract_all(chat)
    expected = {
        v for k, v in vars(KEYS).items() if not k.startswith("_") and isinstance(v, str)
    }
    missing = expected - set(bundle.values)
    assert not missing, f"missing keys: {missing}"
    assert all(isinstance(v, float) for v in bundle.values.values())


def test_extract_all_deterministic():
    chat = _chat([(0, "你好吗"), (1, "我很好"), (0, "周末一起吃饭吗")])
    a = extract_all(chat)
    b = extract_all(chat)
    assert a.values == b.values
    assert [e.turn for e in a.evidence] == [e.turn for e in b.evidence]
