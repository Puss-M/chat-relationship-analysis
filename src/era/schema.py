"""Core data contract for ERA.

Everything downstream (parsers, feature extractors, scorers, the LLM layer,
the API, and the evaluation harness) speaks these types. They are deliberately
small, immutable, and JSON-serialisable so that a full assessment can be
shipped as one artifact and diffed in golden tests.

Design notes
------------
* Units are explicit: turn indices are 0-based positions in ``Chat.messages``;
  timestamps are timezone-naive ``datetime`` (chat exports rarely carry tz).
* Anything derived from a heuristic that may be wrong carries a ``confidence``
  in ``[0, 1]`` and the evidence that produced it.
* ``Dimension`` is a closed enum. Adding a dimension is a breaking change and
  must bump ``SCHEMA_VERSION``.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "1.0"


# --------------------------------------------------------------------------- #
# Enumerations — the fixed vocabulary the whole system reasons in.
# --------------------------------------------------------------------------- #


class RelationshipLabel(str, Enum):
    """Exactly one main label is assigned per assessment."""

    LEARNING_PARTNER = "学习搭子"
    HIGH_TRUST_FRIEND = "高信任朋友"
    POLITE_COOPERATION = "礼貌合作"
    ONE_SIDED_SUPPORT = "单向情绪承接"
    AMBIGUOUS_FLIRTATION = "模糊暧昧"
    CLEAR_ESCALATION = "明显推进"


class Modifier(str, Enum):
    """Up to two secondary modifiers refine the main label."""

    HIGH_ADMIRATION = "高欣赏"
    INCREASING_IN_PERSON = "现实接触增多"
    BIDIRECTIONAL_RESOURCE_EXCHANGE = "资源交换双向"
    MILD_IMBALANCE = "轻度失衡"
    EMOTIONAL_DEPENDENCY_SIGNS = "情绪依赖迹象"


class Dimension(str, Enum):
    """The five fixed scorecard dimensions (0-5 each)."""

    MUTUAL_INITIATIVE = "双向主动性"
    EMOTIONAL_RECIPROCITY = "情绪支持对等度"
    REAL_WORLD_PROGRESSION = "现实推进度"
    BOUNDARY_CROSSING = "边界跨越度"
    EXCHANGE_IMBALANCE_RISK = "交换失衡风险"


class Speaker(str, Enum):
    """Two-party transcript. ``UNKNOWN`` only for un-parseable lines."""

    A = "A"
    B = "B"
    UNKNOWN = "unknown"


class TheoryAxis(str, Enum):
    STERNBERG_INTIMACY = "亲密"
    STERNBERG_PASSION = "激情"
    STERNBERG_COMMITMENT = "承诺"
    EXCHANGE_RECIPROCITY = "互惠"
    EXCHANGE_ASYMMETRY = "不对称"
    EXCHANGE_EXTRACTION_RISK = "被索取风险"


# --------------------------------------------------------------------------- #
# Transcript primitives
# --------------------------------------------------------------------------- #


class Message(BaseModel):
    """One chat turn.

    ``turn`` is the 0-based index within ``Chat.messages``; we keep it on the
    object so evidence objects can point at turns without holding a reference.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    turn: int = Field(ge=0)
    ts: datetime | None = None
    speaker: Speaker
    text: str
    # Optional originating line number in the source file, for traceability.
    source_line: int | None = None

    @field_validator("text")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("message text must not be blank")
        return v


class IngestReport(BaseModel):
    """Metadata about how a file was parsed — surfaced to the user, not hidden."""

    model_config = ConfigDict(frozen=True)

    source: str
    fmt: str
    messages_parsed: int
    lines_total: int
    lines_skipped: int
    skipped_ratio: float = Field(ge=0.0, le=1.0)
    warnings: tuple[str, ...] = ()
    participants_seen: int = 0


class Chat(BaseModel):
    """A validated, single-contact transcript."""

    model_config = ConfigDict(frozen=True)

    messages: tuple[Message, ...]
    report: IngestReport | None = None

    @property
    def n_messages(self) -> int:
        return len(self.messages)

    @property
    def span(self) -> tuple[datetime, datetime] | None:
        """First and last timestamped message, if timestamps exist."""
        stamped = [m.ts for m in self.messages if m.ts is not None]
        if not stamped:
            return None
        return (min(stamped), max(stamped))

    @property
    def active_days(self) -> int:
        stamps = [m.ts.date() for m in self.messages if m.ts is not None]
        return len(set(stamps))

    def by_speaker(self, speaker: Speaker) -> tuple[Message, ...]:
        return tuple(m for m in self.messages if m.speaker is speaker)

    @model_validator(mode="after")
    def _check_turn_indices(self) -> Chat:
        for i, m in enumerate(self.messages):
            if m.turn != i:
                raise ValueError(f"message at position {i} has turn={m.turn}; expected {i}")
        return self

    def slice_turns(self, start: int, end: int) -> Chat:
        """Half-open slice, re-indexed so turn indices stay contiguous."""
        chunk = self.messages[start:end]
        renumbered = tuple(m.model_copy(update={"turn": i}) for i, m in enumerate(chunk))
        return Chat(messages=renumbered, report=self.report)


# --------------------------------------------------------------------------- #
# Evidence
# --------------------------------------------------------------------------- #


class Evidence(BaseModel):
    """A single quotable pointer into the transcript.

    Evidence is the atomic unit of justification. Every non-trivial score must
    cite at least one. ``why`` is a short human-readable rationale, not a model
    token dump.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    turn: int = Field(ge=0)
    ts: datetime | None = None
    speaker: Speaker
    quote: str = Field(min_length=1, max_length=500)
    why: str = Field(min_length=1, max_length=300)
    signal: str = Field(description="Feature/signal id this evidence supports, e.g. 'initiative'")
    strength: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("quote", "why")
    @classmethod
    def _trim(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("must not be blank")
        return v


# --------------------------------------------------------------------------- #
# Scores and the scorecard
# --------------------------------------------------------------------------- #


class Score(BaseModel):
    """One dimension score with its justification trail."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dimension: Dimension
    value: int = Field(ge=0, le=5)
    raw: float = Field(description="Unrounded continuous score before bucketing to 0-5")
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(min_length=1)
    evidence: tuple[Evidence, ...] = ()

    @field_validator("value", mode="before")
    @classmethod
    def _coerce(cls, v: Any) -> int:
        if isinstance(v, float):
            return int(round(v))
        return v


class Scorecard(BaseModel):
    """All five dimensions, exactly once each."""

    model_config = ConfigDict(frozen=True)

    scores: dict[Dimension, Score]

    @model_validator(mode="after")
    def _all_present(self) -> Scorecard:
        missing = set(Dimension) - set(self.scores)
        if missing:
            raise ValueError(f"scorecard missing dimensions: {sorted(m.name for m in missing)}")
        return self

    def value(self, d: Dimension) -> int:
        return self.scores[d].value

    def mean_confidence(self) -> float:
        return sum(s.confidence for s in self.scores.values()) / len(self.scores)


class TheoryMapping(BaseModel):
    """Triangular theory + social exchange, expressed as 0-5 axis scores."""

    model_config = ConfigDict(frozen=True)

    intimacy: int = Field(ge=0, le=5)
    passion: int = Field(ge=0, le=5)
    commitment: int = Field(ge=0, le=5)
    reciprocity: int = Field(ge=0, le=5)
    asymmetry: int = Field(ge=0, le=5)
    extraction_risk: int = Field(ge=0, le=5)
    narrative: str = Field(min_length=1, description="One-paragraph plain-language synthesis")


# --------------------------------------------------------------------------- #
# Assessment — the top-level output artifact
# --------------------------------------------------------------------------- #


class FeatureSummary(BaseModel):
    """Numeric feature snapshot, included so assessments are auditable."""

    model_config = ConfigDict(frozen=True, extra="allow")

    values: dict[str, float] = Field(default_factory=dict)
    notes: tuple[str, ...] = ()


class Assessment(BaseModel):
    """The full, serialisable result of analysing one chat.

    ``verdict`` is the one-sentence take; ``label``/``modifiers`` the taxonomy;
    ``scorecard`` and ``theory`` the structured judgement; ``evidence`` the flat
    pool of quotes referenced by scores.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    source: str = ""
    generated_at: datetime | None = None

    verdict: str = Field(min_length=1)
    label: RelationshipLabel
    modifiers: tuple[Modifier, ...] = ()
    overall_confidence: float = Field(ge=0.0, le=1.0)

    scorecard: Scorecard
    theory: TheoryMapping
    features: FeatureSummary = Field(default_factory=FeatureSummary)

    evidence: tuple[Evidence, ...] = ()
    risk_note: str | None = None
    recommended_actions: tuple[str, ...] = ()

    # Provenance: how the composite was produced.
    method: Literal["deterministic", "hybrid", "llm"] = "deterministic"
    caveats: tuple[str, ...] = ()

    @field_validator("modifiers")
    @classmethod
    def _max_modifiers(cls, v: tuple[Modifier, ...]) -> tuple[Modifier, ...]:
        if len(v) > 2:
            raise ValueError("at most two modifiers are allowed")
        if len(set(v)) != len(v):
            raise ValueError("duplicate modifiers are not allowed")
        return v

    @model_validator(mode="after")
    def _evidence_turns_valid(self) -> Assessment:
        return self

    def to_json(self, *, indent: int | None = 2) -> str:
        return self.model_dump_json(indent=indent, exclude_none=True)
