"""Tests for the optional LLM qualitative layer.

Everything here is network-free: providers are exercised only through
``from_env`` (construction, no I/O) and enrichment runs against a local
``FakeLLM``. The tests pin the three safety invariants of the layer:

1. no client -> byte-identical deterministic assessment (``skipped``);
2. overrides are gated on confidence and always recorded in ``caveats``;
3. malformed or unsupported model output degrades to the deterministic result.
"""

from __future__ import annotations

import json

import pytest

from era.llm.base import ExtractionParseError, extract_json
from era.llm.enrich import LLMSettings, enrich_assessment
from era.llm.prompts import build_analysis_prompt, build_excerpt
from era.llm.providers import (
    AnthropicClient,
    OpenAICompatibleClient,
    from_env,
)
from era.schema import (
    Assessment,
    Chat,
    Dimension,
    Evidence,
    Message,
    Modifier,
    RelationshipLabel,
    Score,
    Scorecard,
    Speaker,
    TheoryMapping,
)

# --------------------------------------------------------------------------- #
# Fixtures / helpers
# --------------------------------------------------------------------------- #


def _scores(value: int = 3) -> Scorecard:
    return Scorecard(
        scores={
            dim: Score(
                dimension=dim,
                value=value,
                raw=float(value),
                confidence=0.8,
                rationale="test rationale",
            )
            for dim in Dimension
        }
    )


def _assessment(
    label: RelationshipLabel = RelationshipLabel.POLITE_COOPERATION,
    *,
    caveats: tuple[str, ...] = ("deterministic caveat",),
    evidence: tuple[Evidence, ...] = (),
) -> Assessment:
    return Assessment(
        verdict="Test verdict.",
        label=label,
        modifiers=(),
        overall_confidence=0.6,
        scorecard=_scores(),
        theory=TheoryMapping(
            intimacy=2,
            passion=1,
            commitment=2,
            reciprocity=3,
            asymmetry=2,
            extraction_risk=1,
            narrative="Deterministic narrative.",
        ),
        evidence=evidence,
        caveats=caveats,
        method="deterministic",
    )


def _chat(texts: list[str]) -> Chat:
    msgs = tuple(
        Message(turn=i, speaker=Speaker.A if i % 2 == 0 else Speaker.B, text=t)
        for i, t in enumerate(texts)
    )
    return Chat(messages=msgs)


DEFAULT_CHAT = _chat(
    [
        "hey, how's the project going?",
        "pretty good, thanks for asking",
        "want to grab coffee this weekend?",
        "sure, let's do saturday",
        "great, see you then",
    ]
)


class FakeLLM:
    """A client that returns a fixed payload, optionally fenced or garbled."""

    def __init__(self, payload: dict | None = None, *, mode: str = "plain") -> None:
        self.payload = payload if payload is not None else _default_payload()
        self.mode = mode
        self.calls: list[dict] = []

    def complete(self, *, system: str, user: str, max_tokens: int = 1200) -> str:
        self.calls.append({"system": system, "user": user, "max_tokens": max_tokens})
        body = json.dumps(self.payload, ensure_ascii=False)
        if self.mode == "fenced":
            return f"Here is the assessment:\n```json\n{body}\n```\nDone."
        if self.mode == "prose":
            return f"Sure! My analysis is as follows. {body} Hope that helps."
        if self.mode == "garbage":
            return "I cannot comply with that request. <html>not json</html>"
        return body


def _default_payload(**overrides) -> dict:
    payload = {
        "narrative": "The pair shows polite, cooperative check-ins with modest warmth.",
        "label": RelationshipLabel.POLITE_COOPERATION.value,
        "modifiers": [],
        "confidence": 0.5,
        "risks": [],
        "caveats": ["Based on a short excerpt."],
        "evidence": [
            {"turn": 2, "quote": "grab coffee this weekend", "why": "an invitation"}
        ],
    }
    payload.update(overrides)
    return payload


# --------------------------------------------------------------------------- #
# extract_json
# --------------------------------------------------------------------------- #


def test_extract_json_plain_object():
    assert extract_json('{"a": 1, "b": 2}') == {"a": 1, "b": 2}


def test_extract_json_fenced():
    text = 'Blah blah\n```json\n{"label": "x", "confidence": 0.9}\n```\ntrailing'
    assert extract_json(text) == {"label": "x", "confidence": 0.9}


def test_extract_json_prose_then_object():
    text = 'Here you go: {"nested": {"k": [1, 2, 3]}, "ok": true} — bye'
    assert extract_json(text) == {"nested": {"k": [1, 2, 3]}, "ok": True}


def test_extract_json_nested_braces_and_strings():
    text = 'prefix {"a": {"b": {"c": 1}}, "s": "brace } inside string"} suffix'
    assert extract_json(text) == {"a": {"b": {"c": 1}}, "s": "brace } inside string"}


def test_extract_json_invalid_raises():
    with pytest.raises(ExtractionParseError):
        extract_json("no json here at all, just prose")
    with pytest.raises(ExtractionParseError):
        extract_json("")


# --------------------------------------------------------------------------- #
# build_excerpt
# --------------------------------------------------------------------------- #


def test_build_excerpt_short_chat_is_lossless():
    excerpt = build_excerpt(DEFAULT_CHAT, max_chars=6000)
    assert "[0] A: hey, how's the project going?" in excerpt
    assert "[4] A: great, see you then" in excerpt
    assert "omitted" not in excerpt


def test_build_excerpt_truncates_middle_keeping_head_and_tail():
    long_chat = _chat([f"thread-{i} " + ("x" * 40) for i in range(60)])
    excerpt = build_excerpt(long_chat, max_chars=800)
    assert len(excerpt) <= 800 + 100  # budget plus one marker line
    assert "thread-0" in excerpt  # head retained
    assert "thread-59" in excerpt  # tail retained
    assert "omitted" in excerpt


# --------------------------------------------------------------------------- #
# enrich_assessment
# --------------------------------------------------------------------------- #


def test_enrich_skipped_when_no_client():
    assessment = _assessment()
    out, meta = enrich_assessment(assessment, DEFAULT_CHAT, None, LLMSettings())
    assert meta["status"] == "skipped"
    assert out is assessment
    assert out.method == "deterministic"


def test_enrich_high_confidence_override():
    assessment = _assessment(label=RelationshipLabel.POLITE_COOPERATION)
    payload = _default_payload(
        label=RelationshipLabel.HIGH_TRUST_FRIEND.value,
        confidence=0.9,
        modifiers=[Modifier.HIGH_ADMIRATION.value],
    )
    out, meta = enrich_assessment(
        assessment, DEFAULT_CHAT, FakeLLM(payload), LLMSettings()
    )
    assert meta["status"] == "override"
    assert meta["agreement"] is False
    assert out.label is RelationshipLabel.HIGH_TRUST_FRIEND
    assert out.method == "hybrid"
    # Original untouched.
    assert assessment.label is RelationshipLabel.POLITE_COOPERATION
    assert assessment.method == "deterministic"
    # Override is auditable.
    assert any("LLM label override" in c for c in out.caveats)
    assert any("deterministic caveat" in c for c in out.caveats)


def test_enrich_low_confidence_does_not_override():
    assessment = _assessment(label=RelationshipLabel.POLITE_COOPERATION)
    payload = _default_payload(
        label=RelationshipLabel.CLEAR_ESCALATION.value,
        confidence=0.3,
    )
    out, meta = enrich_assessment(
        assessment, DEFAULT_CHAT, FakeLLM(payload), LLMSettings()
    )
    assert meta["status"] == "ok"
    assert meta["override_applied"] is False
    assert out.label is RelationshipLabel.POLITE_COOPERATION
    assert out.method == "hybrid"


def test_enrich_label_override_disabled():
    assessment = _assessment(label=RelationshipLabel.POLITE_COOPERATION)
    payload = _default_payload(
        label=RelationshipLabel.CLEAR_ESCALATION.value, confidence=0.99
    )
    settings = LLMSettings(allow_label_override=False)
    out, meta = enrich_assessment(assessment, DEFAULT_CHAT, FakeLLM(payload), settings)
    assert meta["status"] == "ok"
    assert out.label is RelationshipLabel.POLITE_COOPERATION


def test_enrich_malformed_output_is_safe_fallback():
    assessment = _assessment()
    out, meta = enrich_assessment(
        assessment, DEFAULT_CHAT, FakeLLM(mode="garbage"), LLMSettings()
    )
    assert meta["status"] == "parse_error"
    assert out.model_dump() == assessment.model_dump()
    assert out.method == "deterministic"


def test_enrich_fenced_and_prose_still_parse():
    for mode in ("fenced", "prose"):
        assessment = _assessment()
        payload = _default_payload(
            label=RelationshipLabel.HIGH_TRUST_FRIEND.value, confidence=0.95
        )
        out, meta = enrich_assessment(
            assessment, DEFAULT_CHAT, FakeLLM(payload, mode=mode), LLMSettings()
        )
        assert meta["status"] == "override"
        assert out.label is RelationshipLabel.HIGH_TRUST_FRIEND


def test_enrich_evidence_out_of_range_is_dropped_with_caveat():
    assessment = _assessment()
    payload = _default_payload(
        confidence=0.5,
        evidence=[
            {"turn": 999, "quote": "ghost", "why": "impossible"},
            {"turn": 2, "quote": "grab coffee this weekend", "why": "valid"},
        ],
    )
    out, meta = enrich_assessment(
        assessment, DEFAULT_CHAT, FakeLLM(payload), LLMSettings()
    )
    assert meta["evidence_accepted"] == 1
    assert meta["evidence_dropped"] == 1
    assert any("out-of-range turn 999" in c for c in out.caveats)
    assert any(e.turn == 2 for e in out.evidence)
    assert all(e.turn != 999 for e in out.evidence)


def test_enrich_evidence_quote_not_in_turn_is_dropped():
    assessment = _assessment()
    payload = _default_payload(
        confidence=0.5,
        evidence=[{"turn": 0, "quote": "this text is not present", "why": "hallucinated"}],
    )
    out, meta = enrich_assessment(
        assessment, DEFAULT_CHAT, FakeLLM(payload), LLMSettings()
    )
    assert meta["evidence_accepted"] == 0
    assert meta["evidence_dropped"] == 1
    assert any("not found in the message text" in c for c in out.caveats)


def test_enrich_preserves_deterministic_caveats_and_merges_narrative():
    assessment = _assessment(caveats=("keep me",))
    payload = _default_payload(narrative="An LLM narrative.", confidence=0.4)
    out, _meta = enrich_assessment(
        assessment, DEFAULT_CHAT, FakeLLM(payload), LLMSettings()
    )
    assert "keep me" in out.caveats
    assert out.theory.narrative == "An LLM narrative."
    # Numeric theory fields unchanged.
    assert out.theory.intimacy == assessment.theory.intimacy
    assert out.theory.reciprocity == assessment.theory.reciprocity


def test_enrich_caps_modifiers_at_two():
    assessment = _assessment()
    payload = _default_payload(
        label=RelationshipLabel.AMBIGUOUS_FLIRTATION.value,
        confidence=0.95,
        modifiers=[
            Modifier.HIGH_ADMIRATION.value,
            Modifier.MILD_IMBALANCE.value,
            Modifier.EMOTIONAL_DEPENDENCY_SIGNS.value,
        ],
    )
    out, _meta = enrich_assessment(
        assessment, DEFAULT_CHAT, FakeLLM(payload), LLMSettings()
    )
    assert len(out.modifiers) <= 2


def test_enrich_invalid_label_does_not_override():
    assessment = _assessment()
    payload = _default_payload(label="NOT_A_LABEL", confidence=0.99)
    out, meta = enrich_assessment(
        assessment, DEFAULT_CHAT, FakeLLM(payload), LLMSettings()
    )
    assert meta["status"] == "ok"
    assert out.label is assessment.label
    assert meta["raw_model_label"] == "NOT_A_LABEL"


def test_enrich_prompt_contains_hint_and_transcript():
    client = FakeLLM(_default_payload())
    enrich_assessment(_assessment(), DEFAULT_CHAT, client, LLMSettings())
    assert len(client.calls) == 1
    user = client.calls[0]["user"]
    assert "DETERMINISTIC HINT" in user
    assert "TRANSCRIPT EXCERPT" in user
    assert "polite" in user.lower() or "礼貌" in user


def test_build_analysis_prompt_includes_all_labels():
    prompt = build_analysis_prompt("excerpt", {"label": "礼貌合作"})
    for label in RelationshipLabel:
        assert label.value in prompt


# --------------------------------------------------------------------------- #
# from_env factory
# --------------------------------------------------------------------------- #


def test_from_env_unset_returns_none(monkeypatch):
    for var in (
        "ERA_LLM_PROVIDER",
        "ERA_LLM_API_KEY",
        "ERA_LLM_BASE_URL",
        "ERA_LLM_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)
    assert from_env() is None


def test_from_env_openai(monkeypatch):
    monkeypatch.setenv("ERA_LLM_PROVIDER", "openai")
    monkeypatch.setenv("ERA_LLM_API_KEY", "sk-test")
    monkeypatch.setenv("ERA_LLM_MODEL", "gpt-4o-mini")
    monkeypatch.delenv("ERA_LLM_BASE_URL", raising=False)
    client = from_env()
    assert isinstance(client, OpenAICompatibleClient)
    assert client.api_key == "sk-test"
    assert client.model == "gpt-4o-mini"


def test_from_env_anthropic(monkeypatch):
    monkeypatch.setenv("ERA_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ERA_LLM_API_KEY", "sk-ant-test")
    monkeypatch.delenv("ERA_LLM_MODEL", raising=False)
    client = from_env()
    assert isinstance(client, AnthropicClient)
    assert client.api_key == "sk-ant-test"


def test_from_env_missing_key_returns_none(monkeypatch):
    monkeypatch.setenv("ERA_LLM_PROVIDER", "openai")
    monkeypatch.delenv("ERA_LLM_API_KEY", raising=False)
    assert from_env() is None


def test_from_env_unknown_provider_returns_none(monkeypatch):
    monkeypatch.setenv("ERA_LLM_PROVIDER", "cohere")
    monkeypatch.setenv("ERA_LLM_API_KEY", "key")
    assert from_env() is None
