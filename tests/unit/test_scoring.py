"""Tests for the deterministic scoring layer.

Covers the bucket mapping, the five dimension functions, every label branch of
the decision tree, modifier capping, theory mapping ranges, and an end-to-end
assembly from a hand-built feature bundle.
"""

from __future__ import annotations

from datetime import datetime

import pytest

from era.config import KEYS, RUBRIC_BOUNDS
from era.features.base import FeatureBundle
from era.schema import (
    Assessment,
    Chat,
    Dimension,
    Evidence,
    IngestReport,
    Message,
    Modifier,
    RelationshipLabel,
    Score,
    Speaker,
)
from era.scoring import dimensions as dims
from era.scoring.assemble import ALLOWED_ACTIONS, assemble_assessment
from era.scoring.bucket import bucket, confidence_from_features
from era.scoring.rules import assign_label
from era.scoring.scorer import map_theory, score

# --------------------------------------------------------------------------- #
# Fixtures / helpers
# --------------------------------------------------------------------------- #


def _chat(n: int = 24, *, with_ts: bool = True, skipped: float = 0.0) -> Chat:
    msgs = []
    for i in range(n):
        msgs.append(
            Message(
                turn=i,
                ts=datetime(2026, 1, 1, 12, i % 60) if with_ts else None,
                speaker=Speaker.A if i % 2 == 0 else Speaker.B,
                text=f"message {i}",
            )
        )
    report = IngestReport(
        source="test",
        fmt="txt",
        messages_parsed=n,
        lines_total=max(n, 1),
        lines_skipped=round(skipped * max(n, 1)),
        skipped_ratio=skipped,
    )
    return Chat(messages=tuple(msgs), report=report)


def _scores(**kw: int) -> dict[Dimension, int]:
    """Build a full score dict; unspecified dimensions default to 0."""
    base: dict[Dimension, int] = dict.fromkeys(Dimension, 0)
    for name, value in kw.items():
        base[Dimension[name.upper()]] = value
    return base


def _ev(turn: int, signal: str, quote: str = "quote", strength: float = 1.0) -> Evidence:
    return Evidence(
        turn=turn,
        ts=None,
        speaker=Speaker.A if turn % 2 == 0 else Speaker.B,
        quote=quote,
        why="why it matters",
        signal=signal,
        strength=strength,
    )


# --------------------------------------------------------------------------- #
# bucket
# --------------------------------------------------------------------------- #


def test_bucket_boundaries():
    assert bucket(0.0) == 0
    assert bucket(RUBRIC_BOUNDS[0] - 1e-6) == 0
    assert bucket(RUBRIC_BOUNDS[0]) == 1
    assert bucket(RUBRIC_BOUNDS[1]) == 2
    assert bucket(RUBRIC_BOUNDS[2]) == 3
    assert bucket(RUBRIC_BOUNDS[3]) == 4
    assert bucket(RUBRIC_BOUNDS[4]) == 5
    assert bucket(1.0) == 5


def test_bucket_monotonic():
    prev = -1
    for i in range(0, 101):
        b = bucket(i / 100.0)
        assert 0 <= b <= 5
        assert b >= prev
        prev = b


def test_bucket_clamps_out_of_range():
    assert bucket(-5.0) == 0
    assert bucket(9.0) == 5
    assert bucket(float("nan")) == 0


def test_bucket_custom_bounds():
    assert bucket(0.5, bounds=(0.5,)) == 1
    assert bucket(0.49, bounds=(0.5,)) == 0


# --------------------------------------------------------------------------- #
# confidence
# --------------------------------------------------------------------------- #


def test_confidence_monotonic_in_volume():
    low = confidence_from_features(0, 0.0, True)
    high = confidence_from_features(100, 0.0, True)
    assert high > low


def test_confidence_drops_with_skip_and_no_timestamps():
    clean = confidence_from_features(30, 0.0, True)
    skip = confidence_from_features(30, 0.5, True)
    no_ts = confidence_from_features(30, 0.0, False)
    assert clean > skip
    assert clean > no_ts


def test_confidence_capped():
    assert confidence_from_features(1_000_000, 0.0, True) <= 0.95
    assert confidence_from_features(0, 1.0, False) >= 0.0


# --------------------------------------------------------------------------- #
# dimensions
# --------------------------------------------------------------------------- #


def test_mutual_initiative_high_vs_low():
    high = {
        KEYS.INIT_BALANCE: 1.0,
        KEYS.FOLLOWUP_BALANCE: 1.0,
        KEYS.BALANCE: 1.0,
        KEYS.INIT_A: 5,
        KEYS.INIT_B: 5,
    }
    low = {
        KEYS.INIT_BALANCE: 0.0,
        KEYS.FOLLOWUP_BALANCE: 0.0,
        KEYS.BALANCE: 0.1,
        KEYS.INIT_A: 10,
        KEYS.INIT_B: 0,
    }
    hi_c, hi_r = dims.mutual_initiative(high)
    lo_c, _ = dims.mutual_initiative(low)
    assert hi_c > lo_c
    assert 0.0 <= lo_c <= hi_c <= 1.0
    assert hi_r


def test_mutual_initiative_empty_is_zeroish():
    c, r = dims.mutual_initiative({})
    assert c == 0.0
    assert r


def test_emotional_reciprocity_high_vs_low():
    high = {
        KEYS.SUPPORT_BALANCE: 0.95,
        KEYS.DISCLOSURE_BALANCE: 0.9,
        KEYS.POSITIVE_BALANCE: 0.9,
        KEYS.SUPPORT_GIVEN_A: 4,
        KEYS.SUPPORT_GIVEN_B: 4,
    }
    low = {
        KEYS.SUPPORT_BALANCE: 0.1,
        KEYS.DISCLOSURE_BALANCE: 0.1,
        KEYS.POSITIVE_BALANCE: 0.2,
        KEYS.SUPPORT_GIVEN_A: 5,
        KEYS.SUPPORT_GIVEN_B: 0,
    }
    hi_c, hi_r = dims.emotional_reciprocity(high)
    lo_c, _ = dims.emotional_reciprocity(low)
    assert hi_c > lo_c
    assert 0.0 <= lo_c <= hi_c <= 1.0
    assert hi_r


def test_real_world_progression_scaling_and_bonus():
    base = {KEYS.INVITE_TOTAL: 3, KEYS.REAL_WORLD_CUES: 3}
    no_bonus_c, _ = dims.real_world_progression(base)
    both = dict(base, **{KEYS.INVITE_A: 2, KEYS.INVITE_B: 1})
    bonus_c, bonus_r = dims.real_world_progression(both)
    assert bonus_c > no_bonus_c
    assert bonus_c <= 1.0
    assert bonus_r


def test_real_world_progression_caps():
    caps = {
        KEYS.INVITE_TOTAL: 100,
        KEYS.REAL_WORLD_CUES: 100,
        KEYS.INVITE_A: 1,
        KEYS.INVITE_B: 1,
    }
    c, _ = dims.real_world_progression(caps)
    assert c <= 1.0


def test_boundary_crossing_mutual_beats_one_sided():
    mutual = {
        KEYS.FLIRT_A: 3,
        KEYS.FLIRT_B: 3,
        KEYS.FLIRT_BALANCE: 1.0,
        KEYS.EXCLUSIVITY: 3,
    }
    one_sided = {
        KEYS.FLIRT_A: 6,
        KEYS.FLIRT_B: 0,
        KEYS.FLIRT_BALANCE: 0.0,
        KEYS.EXCLUSIVITY: 3,
    }
    mut_c, mut_r = dims.boundary_crossing(mutual)
    one_c, _ = dims.boundary_crossing(one_sided)
    assert mut_c > one_c
    assert 0.0 <= one_c <= mut_c <= 1.0
    assert mut_r


def test_boundary_crossing_requires_exclusivity_for_high():
    flirt_only = {KEYS.FLIRT_A: 3, KEYS.FLIRT_B: 3, KEYS.FLIRT_BALANCE: 1.0, KEYS.EXCLUSIVITY: 0}
    c, _ = dims.boundary_crossing(flirt_only)
    assert c < 0.5


def test_exchange_imbalance_neutral_vs_extractive():
    neutral = {
        KEYS.EXTRACTION: 0.5,
        KEYS.SUPPORT_BALANCE: 1.0,
        KEYS.REQUEST_A: 2,
        KEYS.REQUEST_B: 2,
    }
    extractive = {
        KEYS.EXTRACTION: 0.95,
        KEYS.SUPPORT_BALANCE: 0.1,
        KEYS.REQUEST_A: 8,
        KEYS.REQUEST_B: 0,
    }
    n_c, n_r = dims.exchange_imbalance_risk(neutral)
    e_c, _ = dims.exchange_imbalance_risk(extractive)
    assert n_c < e_c
    assert 0.0 <= n_c <= e_c <= 1.0
    assert n_r


def test_exchange_imbalance_default_extraction_neutral():
    c, _ = dims.exchange_imbalance_risk({KEYS.SUPPORT_BALANCE: 1.0})
    assert c == 0.0


# --------------------------------------------------------------------------- #
# label rules — every branch
# --------------------------------------------------------------------------- #


def test_label_one_sided_support():
    label, _ = assign_label(
        _scores(exchange_imbalance_risk=3, emotional_reciprocity=2)
    )
    assert label is RelationshipLabel.ONE_SIDED_SUPPORT


def test_label_clear_escalation():
    # risk/reciprocity must not trigger branch 1.
    label, _ = assign_label(
        _scores(
            exchange_imbalance_risk=1,
            emotional_reciprocity=2,
            boundary_crossing=4,
            real_world_progression=3,
        )
    )
    assert label is RelationshipLabel.CLEAR_ESCALATION


def test_label_ambiguous_flirtation():
    label, _ = assign_label(
        _scores(
            exchange_imbalance_risk=1,
            emotional_reciprocity=3,
            boundary_crossing=3,
            real_world_progression=2,
        )
    )
    assert label is RelationshipLabel.AMBIGUOUS_FLIRTATION


def test_label_high_trust_friend():
    label, _ = assign_label(
        _scores(
            exchange_imbalance_risk=1,
            mutual_initiative=3,
            emotional_reciprocity=3,
            boundary_crossing=2,
        )
    )
    assert label is RelationshipLabel.HIGH_TRUST_FRIEND


def test_label_learning_partner():
    # A learning partner needs learning-discourse evidence in context.
    label, _ = assign_label(
        _scores(
            exchange_imbalance_risk=1,
            mutual_initiative=2,
            emotional_reciprocity=2,
            real_world_progression=1,
            boundary_crossing=1,
        ),
        {"_context": {KEYS.LEARNING_CUES: 5.0, KEYS.WORK_CUES: 0.0}},
    )
    assert label is RelationshipLabel.LEARNING_PARTNER


def test_label_polite_cooperation():
    label, _ = assign_label(
        _scores(
            exchange_imbalance_risk=0,
            mutual_initiative=1,
            emotional_reciprocity=1,
            real_world_progression=0,
            boundary_crossing=0,
        )
    )
    assert label is RelationshipLabel.POLITE_COOPERATION


def test_work_chat_without_learning_discourse_is_polite():
    """High initiative but work-register and no learning language → polite, not
    a learning-partner bond."""
    label, _ = assign_label(
        _scores(
            exchange_imbalance_risk=1,
            mutual_initiative=3,
            emotional_reciprocity=1,
            real_world_progression=0,
            boundary_crossing=0,
        ),
        {"_context": {KEYS.LEARNING_CUES: 1.0, KEYS.WORK_CUES: 4.0}},
    )
    assert label is RelationshipLabel.POLITE_COOPERATION


def test_label_branches_are_all_reachable():
    """All six labels appear across a spread of score dicts."""
    learn_ctx = {"_context": {KEYS.LEARNING_CUES: 5.0, KEYS.WORK_CUES: 0.0}}
    cases = [
        _scores(exchange_imbalance_risk=4, emotional_reciprocity=1),
        _scores(exchange_imbalance_risk=0, boundary_crossing=5, real_world_progression=4),
        _scores(boundary_crossing=3, real_world_progression=1),
        _scores(mutual_initiative=4, emotional_reciprocity=4, boundary_crossing=1),
        _scores(mutual_initiative=2, real_world_progression=0, boundary_crossing=0),
        _scores(mutual_initiative=1, emotional_reciprocity=1),
    ]
    labels = {assign_label(c)[0] for c in cases[:4]}
    labels.add(assign_label(cases[4], learn_ctx)[0])
    labels.add(assign_label(cases[5])[0])
    assert labels == set(RelationshipLabel)


# --------------------------------------------------------------------------- #
# modifiers
# --------------------------------------------------------------------------- #


def test_modifiers_capped_at_two():
    scores = _scores(exchange_imbalance_risk=4)
    hint = {
        "praise": 10,
        "invite_both_sides": True,
        "request_both_sides": True,
        "praise_high": True,
    }
    _, modifiers = assign_label(scores, hint)
    assert len(modifiers) <= 2
    assert len(set(modifiers)) == len(modifiers)


def test_dependency_and_mild_imbalance_are_exclusive():
    _, dep = assign_label(_scores(exchange_imbalance_risk=3))
    _, mild = assign_label(_scores(exchange_imbalance_risk=2))
    assert Modifier.EMOTIONAL_DEPENDENCY_SIGNS in dep
    assert Modifier.MILD_IMBALANCE in mild
    assert Modifier.MILD_IMBALANCE not in dep
    assert Modifier.EMOTIONAL_DEPENDENCY_SIGNS not in mild


def test_high_admiration_from_praise_hint():
    _, modifiers = assign_label(_scores(), {"praise": 5})
    assert Modifier.HIGH_ADMIRATION in modifiers


def test_invite_and_request_modifiers():
    _, modifiers = assign_label(
        _scores(), {"invite_both_sides": True, "request_both_sides": True}
    )
    assert Modifier.INCREASING_IN_PERSON in modifiers
    assert Modifier.BIDIRECTIONAL_RESOURCE_EXCHANGE in modifiers
    assert len(modifiers) == 2


# --------------------------------------------------------------------------- #
# scorer + theory
# --------------------------------------------------------------------------- #


def _bundle() -> FeatureBundle:
    values = {
        KEYS.N_MESSAGES: 24,
        KEYS.BALANCE: 0.9,
        KEYS.INIT_A: 4,
        KEYS.INIT_B: 3,
        KEYS.INIT_BALANCE: 0.85,
        KEYS.FOLLOWUP_BALANCE: 0.8,
        KEYS.SUPPORT_BALANCE: 0.85,
        KEYS.DISCLOSURE_BALANCE: 0.7,
        KEYS.POSITIVE_BALANCE: 0.8,
        KEYS.SUPPORT_GIVEN_A: 3,
        KEYS.SUPPORT_GIVEN_B: 3,
        KEYS.INVITE_A: 2,
        KEYS.INVITE_B: 1,
        KEYS.INVITE_TOTAL: 3,
        KEYS.REAL_WORLD_CUES: 3,
        KEYS.FLIRT_A: 1,
        KEYS.FLIRT_B: 1,
        KEYS.FLIRT_BALANCE: 0.9,
        KEYS.EXCLUSIVITY: 1,
        KEYS.EXTRACTION: 0.5,
        KEYS.REQUEST_A: 1,
        KEYS.REQUEST_B: 1,
        KEYS.PRAISE_A: 2,
        KEYS.PRAISE_B: 0,
    }
    evidence = [
        _ev(0, "initiative", "我先开个头", strength=0.9),
        _ev(1, "support", "没事我在", strength=0.8),
        _ev(2, "invite", "周末一起吃饭?", strength=0.7),
        _ev(3, "flirt", "你真的很可爱", strength=0.6),
        _ev(4, "request", "帮我看看这个", strength=0.5),
    ]
    return FeatureBundle(values=values, evidence=evidence, notes=["synthetic"])


def test_score_builds_all_dimensions():
    chat = _chat()
    sc = score(chat, _bundle())
    assert set(sc.scores) == set(Dimension)
    for dim, s in sc.scores.items():
        assert isinstance(s, Score)
        assert s.dimension is dim
        assert 0 <= s.value <= 5
        assert 0.0 <= s.raw <= 1.0
        assert 0.0 <= s.confidence <= 0.95
        assert s.rationale


def test_score_evidence_subset():
    chat = _chat()
    sc = score(chat, _bundle())
    all_signals = {ev.signal for b in sc.scores.values() for ev in b.evidence}
    # Every cited evidence signal must come from the bundle.
    bundle_signals = {ev.signal for ev in _bundle().evidence}
    assert all_signals <= bundle_signals
    # Initiative evidence lands on the initiative dimension.
    init_ev = sc.scores[Dimension.MUTUAL_INITIATIVE].evidence
    assert any(ev.signal == "initiative" for ev in init_ev)
    # Flirt does not land on the initiative dimension.
    assert not any(ev.signal == "flirt" for ev in init_ev)


def test_map_theory_ranges():
    chat = _chat()
    bundle = _bundle()
    sc = score(chat, bundle)
    theory = map_theory(sc, bundle.values)
    for axis in (
        theory.intimacy,
        theory.passion,
        theory.commitment,
        theory.reciprocity,
        theory.asymmetry,
        theory.extraction_risk,
    ):
        assert 0 <= axis <= 5
    assert theory.narrative


def test_map_theory_reasonable_direction():
    chat = _chat()
    bundle = _bundle()
    sc = score(chat, bundle)
    theory = map_theory(sc, bundle.values)
    # A balanced, supportive bundle should read low risk.
    assert theory.extraction_risk <= 2
    assert theory.intimacy >= 2


# --------------------------------------------------------------------------- #
# assemble — end to end
# --------------------------------------------------------------------------- #


def test_assemble_produces_valid_assessment():
    chat = _chat()
    bundle = _bundle()
    result = assemble_assessment(chat, bundle, source="unit-test")
    assert isinstance(result, Assessment)
    assert result.source == "unit-test"
    assert result.generated_at is not None
    assert result.verdict
    assert result.method == "deterministic"
    assert set(result.scorecard.scores) == set(Dimension)
    assert 0.0 <= result.overall_confidence <= 0.95
    assert result.features.values == bundle.values
    assert result.features.notes == tuple(bundle.notes)
    assert all(a in ALLOWED_ACTIONS for a in result.recommended_actions)
    assert len(result.modifiers) <= 2
    # Serialises without error.
    assert result.to_json()


def test_assemble_collects_flat_evidence_pool():
    chat = _chat()
    bundle = _bundle()
    result = assemble_assessment(chat, bundle, source="x")
    assert len(result.evidence) >= 1
    turns = [ev.turn for ev in result.evidence]
    assert turns == sorted(turns)
    # No duplicate (turn, signal) pairs.
    keys = [(ev.turn, ev.signal) for ev in result.evidence]
    assert len(keys) == len(set(keys))


def test_assemble_risk_note_when_imbalance_high():
    values = {
        KEYS.SUPPORT_BALANCE: 0.1,
        KEYS.SUPPORT_GIVEN_A: 3,  # a real, one-sided emotional channel exists
        KEYS.SUPPORT_GIVEN_B: 0,
        KEYS.EXTRACTION: 0.95,
        KEYS.REQUEST_A: 9,
        KEYS.REQUEST_B: 0,
        KEYS.PRAISE_A: 0,
        KEYS.PRAISE_B: 0,
    }
    chat = _chat()
    bundle = FeatureBundle(values=values, evidence=[_ev(0, "request")])
    result = assemble_assessment(chat, bundle, source="risky")
    assert result.scorecard.value(Dimension.EXCHANGE_IMBALANCE_RISK) >= 3
    assert result.risk_note is not None
    assert result.label is RelationshipLabel.ONE_SIDED_SUPPORT


def test_task_only_asymmetry_is_not_one_sided_support():
    """A collaborative chat with task requests but no emotional exchange is not
    emotional extraction: it must not be labelled ONE_SIDED_SUPPORT."""
    values = {
        KEYS.REQUEST_A: 0,
        KEYS.REQUEST_B: 6,
        KEYS.EXTRACTION: 0.0,
        KEYS.SUPPORT_GIVEN_A: 0,
        KEYS.SUPPORT_GIVEN_B: 0,
        KEYS.DISCLOSURE_A: 0,
        KEYS.DISCLOSURE_B: 0,
        KEYS.INVITE_A: 0,
        KEYS.INVITE_B: 0,
        KEYS.PRAISE_A: 0,
        KEYS.PRAISE_B: 0,
    }
    chat = _chat()
    bundle = FeatureBundle(values=values, evidence=[])
    result = assemble_assessment(chat, bundle, source="work")
    assert result.label is not RelationshipLabel.ONE_SIDED_SUPPORT


def test_assemble_short_transcript_caveat():
    chat = _chat(n=2)
    bundle = FeatureBundle(values={KEYS.EXTRACTION: 0.5, KEYS.SUPPORT_BALANCE: 1.0})
    result = assemble_assessment(chat, bundle, source="tiny")
    assert any("样本量过小" in c for c in result.caveats)
    assert result.overall_confidence < 0.5


def test_assemble_clearly_escalating():
    values = {
        KEYS.FLIRT_A: 4,
        KEYS.FLIRT_B: 4,
        KEYS.FLIRT_BALANCE: 0.95,
        KEYS.EXCLUSIVITY: 4,
        KEYS.INVITE_A: 3,
        KEYS.INVITE_B: 3,
        KEYS.INVITE_TOTAL: 6,
        KEYS.REAL_WORLD_CUES: 6,
        KEYS.EXTRACTION: 0.5,
        KEYS.SUPPORT_BALANCE: 0.8,
        KEYS.PRAISE_A: 1,
        KEYS.PRAISE_B: 1,
    }
    chat = _chat()
    bundle = FeatureBundle(values=values, evidence=[_ev(0, "flirt"), _ev(1, "invite")])
    result = assemble_assessment(chat, bundle, source="hot")
    assert result.label is RelationshipLabel.CLEAR_ESCALATION


@pytest.mark.parametrize("n_messages", [4, 10, 20, 60])
def test_assemble_confidence_bounds(n_messages):
    chat = _chat(n=n_messages)
    bundle = _bundle()
    result = assemble_assessment(chat, bundle, source="n")
    assert 0.0 <= result.overall_confidence <= 0.95
