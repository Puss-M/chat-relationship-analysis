"""Pydantic request/response models for the ERA HTTP API.

These models are deliberately thin: they add transport-level concerns (length
limits, optional fields) on top of the canonical :mod:`era.schema` contract.
The ``Assessment`` type remains the single source of truth for what a result
looks like, so API clients and the deterministic core cannot drift apart.

Every model here is JSON-serialisable with ``model_dump()`` and is safe to
import without the analysis core, which keeps the OpenAPI schema available
even while ``era.pipeline`` is unavailable.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

from era.schema import Assessment


class AnalyseRequest(BaseModel):
    """Body for the JSON analysis endpoint.

    ``format`` (spelled ``format`` in JSON for client ergonomics) is a parser id
    such as ``"wechat"``; ``None`` means auto-detect. ``source`` is a free-text
    label echoed back on the assessment for traceability.
    """

    model_config = ConfigDict(extra="forbid")

    text: str = Field(
        min_length=1,
        description="Raw chat export text (WeChat/QQ/WhatsApp/generic).",
    )
    format: str | None = Field(
        default=None,
        description="Parser id to use; omit for auto-detection.",
    )
    source: str | None = Field(
        default=None,
        max_length=500,
        description="Optional human-readable source label for provenance.",
    )

    @field_validator("text")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must contain non-whitespace content")
        return v

    @field_validator("format")
    @classmethod
    def _clean_format(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = v.strip()
        return v or None


class AnalyseResponse(BaseModel):
    """Optional envelope wrapping an :class:`~era.schema.Assessment`.

    The single-item endpoints return the assessment directly for convenience;
    this envelope is available to integrators who prefer a stable top-level
    object (and for future batch endpoints).
    """

    model_config = ConfigDict(extra="forbid")

    assessment: Assessment

    @classmethod
    def from_assessment(cls, assessment: Assessment) -> AnalyseResponse:
        """Wrap an assessment in the response envelope."""
        return cls(assessment=assessment)


class HealthResponse(BaseModel):
    """Liveness payload; ``formats`` lists parser ids known to the ingest layer."""

    model_config = ConfigDict(extra="forbid")

    status: str = Field(default="ok", description="Always 'ok' when the process is up.")
    version: str = Field(description="API version string.")
    formats: list[str] = Field(
        default_factory=list,
        description="Registered parser ids; empty when the ingest layer is unavailable.",
    )


class FormatInfo(BaseModel):
    """One supported transcript format."""

    model_config = ConfigDict(extra="forbid")

    fmt: str = Field(description="Parser id, e.g. 'wechat'.")
    description: str = Field(description="Human-readable description of the format.")


class ErrorResponse(BaseModel):
    """Error payload used in OpenAPI docs for 4xx/5xx responses."""

    model_config = ConfigDict(extra="forbid")

    detail: str = Field(description="Human-readable error message; never a traceback.")
