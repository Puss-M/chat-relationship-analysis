"""Contract tests for the core schema.

These pin the public data model so parallel development cannot silently break
the shared vocabulary. If one of these fails, the change is a schema break.
"""

from __future__ import annotations

from datetime import datetime

import pytest

from era.schema import (
    SCHEMA_VERSION,
    Assessment,
    Chat,
    Dimension,
    Evidence,
    IngestReport,
    Message,
    Modifier,
    RelationshipLabel,
    Score,
    Scorecard,
    Speaker,
    TheoryMapping,
)


def _chat(n: int = 6) -> Chat:
    msgs = []
    for i in range(n):
        msgs.append(
            Message(
                turn=i,
                ts=datetime(2026, 1, 1, 12, i),
                speaker=Speaker.A if i % 2 == 0 else Speaker.B,
                text=f"message {i}",
            )
        )
    return Chat(messages=tuple(msgs))


def test_schema_version_present():
    assert SCHEMA_VERSION


def test_message_rejects_blank_text():
    with pytest.raises(ValueError):
        Message(turn=0, speaker=Speaker.A, text="   ")


def test_chat_validates_turn_indices():
    msgs = (
        Message(turn=0, speaker=Speaker.A, text="a"),
        Message(turn=2, speaker=Speaker.B, text="b"),
    )
    with pytest.raises(ValueError, match="turn="):
        Chat(messages=msgs)


def test_chat_properties():
    c = _chat(6)
    assert c.n_messages == 6
    assert c.active_days == 1
    assert c.span is not None
    assert len(c.by_speaker(Speaker.A)) == 3


def test_slice_renumbers_turns():
    c = _chat(6)
    s = c.slice_turns(2, 5)
    assert s.n_messages == 3
    assert [m.turn for m in s.messages] == [0, 1, 2]


def test_scorecard_requires_all_dimensions():
    one = Score(dimension=Dimension.MUTUAL_INITIATIVE, value=3, raw=0.5, confidence=0.8,
                rationale="ok")
    with pytest.raises(ValueError, match="missing"):
        Scorecard(scores={Dimension.MUTUAL_INITIATIVE: one})


def test_score_clamps_value_range():
    with pytest.raises(ValueError):
        Score(dimension=Dimension.MUTUAL_INITIATIVE, value=6, raw=1.2, confidence=0.5,
              rationale="x")


def test_score_rounds_float_value():
    s = Score(dimension=Dimension.MUTUAL_INITIATIVE, value=3.4, raw=0.34, confidence=0.5,
              rationale="x")
    assert s.value == 3


def test_modifiers_capped_at_two():
    base = _scorecard()
    with pytest.raises(ValueError, match="two modifiers"):
        Assessment(
            verdict="v",
            label=RelationshipLabel.HIGH_TRUST_FRIEND,
            modifiers=(Modifier.HIGH_ADMIRATION, Modifier.MILD_IMBALANCE,
                       Modifier.EMOTIONAL_DEPENDENCY_SIGNS),
            overall_confidence=0.5,
            scorecard=base,
            theory=_theory(),
        )


def test_assessment_json_roundtrip():
    a = Assessment(
        verdict="hi",
        label=RelationshipLabel.LEARNING_PARTNER,
        overall_confidence=0.7,
        scorecard=_scorecard(),
        theory=_theory(),
        evidence=(
            Evidence(turn=0, speaker=Speaker.A, quote="hi", why="greeting", signal="positive"),
        ),
    )
    js = a.to_json()
    again = Assessment.model_validate_json(js)
    assert again.label == a.label
    assert again.scorecard.value(Dimension.MUTUAL_INITIATIVE) == 3


def test_ingest_report_ratio():
    r = IngestReport(source="x", fmt="generic", messages_parsed=8, lines_total=10,
                     lines_skipped=2, skipped_ratio=0.2)
    assert r.skipped_ratio == pytest.approx(0.2)


def test_evidence_rejects_blank_why():
    with pytest.raises(ValueError):
        Evidence(turn=0, speaker=Speaker.A, quote="q", why=" ", signal="s")


def _scorecard() -> Scorecard:
    return Scorecard(
        scores={
            d: Score(dimension=d, value=3, raw=0.5, confidence=0.6, rationale="r")
            for d in Dimension
        }
    )


def _theory() -> TheoryMapping:
    return TheoryMapping(intimacy=3, passion=1, commitment=1, reciprocity=3, asymmetry=2,
                         extraction_risk=1, narrative="n")
