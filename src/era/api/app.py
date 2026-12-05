"""FastAPI application for ERA — evidence-grounded relationship assessment.

Design
------
* **Stateless.** Every request is parsed and scored from scratch; nothing is
  cached between calls and no global mutable state is shared. Scaling out is
  just running more processes.
* **Thin.** The API adds transport concerns only: validation, error mapping,
  upload limits and CORS. All analysis lives in :mod:`era.pipeline` and all
  rendering in :mod:`era.report.render`.
* **Lazy core.** ``era.pipeline`` pulls in the ingest/features/scoring
  packages. Those are imported *inside* request handlers and inside
  :class:`Assessor` methods so that importing this module (and serving
  ``/openapi.json``, ``/health``) never fails if the core is unavailable.
* **No tracebacks on the wire.** :class:`~era.ingest.base.ParseError` becomes
  422; anything else becomes a 500 with a generic detail.

Run with::

    uvicorn era.api.app:app --reload
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse

from era.api.models import (
    AnalyseRequest,
    ErrorResponse,
    FormatInfo,
    HealthResponse,
)
from era.schema import Assessment

__version__ = "1.0.0"

# 2 MiB hard cap on uploaded transcripts. Text exports are tiny; anything
# larger is almost certainly a mistake (or an attack) and is rejected early.
MAX_UPLOAD_BYTES = 2 * 1024 * 1024

logger = logging.getLogger("era.api")

app = FastAPI(
    title="ERA API",
    version="1.0.0",
    description="Evidence-grounded relationship assessment",
)

# The bundled web demo runs from file:// or a local dev server. Only loopback
# origins are allowed; there is no credentialed access to protect.
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------- #
# Core access — everything here imports era.pipeline lazily.
# --------------------------------------------------------------------------- #


def _parse_error_types() -> tuple[type[BaseException], ...]:
    """Exception types meaning "the client sent something unparseable".

    Imported lazily: ``era.ingest.base`` is small now but ``era.pipeline`` is
    not importable until the ingest/features/scoring packages are complete.
    ``KeyError`` is included because asking for an unknown ``format`` id makes
    the registry lookup raise it.
    """
    try:
        from era.ingest.base import ParseError
    except Exception:  # pragma: no cover - core always present at integration time
        return (ValueError, KeyError)
    return (ParseError, KeyError)


def _describe_error(exc: BaseException) -> str:
    """Turn an exception into a message safe to return to a client."""
    if isinstance(exc, KeyError) and exc.args:
        return str(exc.args[0])
    text = str(exc).strip()
    return text or type(exc).__name__


class Assessor:
    """Thin adapter over :mod:`era.pipeline`, injectable via dependency override.

    Tests replace this through ``app.dependency_overrides[get_assessor]`` to
    avoid running the real pipeline, or to simulate core failures.
    """

    def formats(self) -> list[FormatInfo]:
        """Registered parser id -> description. Empty if ingest is unavailable."""
        try:
            from era.ingest import base, registry

            registry.load_default_parsers()
            available: dict[str, str] = base.available()
        except Exception:
            logger.debug("ingest registry unavailable", exc_info=True)
            return []
        return [FormatInfo(fmt=fmt, description=desc) for fmt, desc in available.items()]

    def analyse_text(self, text: str, fmt: str | None = None, source: str | None = None) -> Assessment:
        """Parse + score raw transcript text."""
        from era import pipeline

        return pipeline.analyse_text(text, fmt=fmt, source=source or "<api>")

    def analyse_bytes(self, data: bytes, fmt: str | None = None, source: str | None = None) -> Assessment:
        """Decode uploaded bytes then analyse them.

        ``errors="replace"`` keeps a latin-1 file from becoming a hard 500; the
        ingest report surfaces the damage to the caller.
        """
        if len(data) > MAX_UPLOAD_BYTES:
            raise ValueError(f"upload exceeds {MAX_UPLOAD_BYTES} bytes")
        text = data.decode("utf-8", errors="replace")
        return self.analyse_text(text, fmt=fmt, source=source)

    def render_markdown(self, assessment: Assessment) -> str:
        """Render an assessment to the markdown report used by the web demo."""
        from era.report.render import render

        return render(assessment, "markdown")


def get_assessor() -> Assessor:
    """Dependency hook. Override in tests via ``app.dependency_overrides``."""
    return Assessor()


# --------------------------------------------------------------------------- #
# Error translation
# --------------------------------------------------------------------------- #


def _handle(exc: Exception) -> HTTPException:
    """Map any exception to an HTTPException with a client-safe detail."""
    if isinstance(exc, HTTPException):
        return exc
    if isinstance(exc, (*_parse_error_types(), ValueError)):
        return HTTPException(status_code=422, detail=_describe_error(exc))
    logger.exception("unhandled error in ERA API")
    return HTTPException(
        status_code=500,
        detail=f"internal error ({type(exc).__name__})",
    )


_COMMON_RESPONSES: dict[int | str, dict[str, Any]] = {
    422: {"model": ErrorResponse, "description": "Unparseable or invalid input"},
    500: {"model": ErrorResponse, "description": "Internal error"},
}


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #


@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health(assessor: Assessor = Depends(get_assessor)) -> HealthResponse:
    """Liveness probe. Cheap; safe to hit every few seconds."""
    try:
        formats = [f.fmt for f in assessor.formats()]
    except Exception:  # pragma: no cover - defensive
        formats = []
    return HealthResponse(status="ok", version=app.version, formats=formats)


@app.get("/formats", response_model=list[FormatInfo], tags=["meta"])
def formats(assessor: Assessor = Depends(get_assessor)) -> list[FormatInfo]:
    """List the transcript formats the ingest layer can parse."""
    try:
        return assessor.formats()
    except Exception as exc:  # pragma: no cover - defensive
        raise _handle(exc) from exc


@app.get("/schema", tags=["meta"])
def assessment_schema() -> dict[str, Any]:
    """JSON Schema for :class:`~era.schema.Assessment`, for integrators."""
    return Assessment.model_json_schema()


@app.post(
    "/analyse",
    response_model=Assessment,
    responses=_COMMON_RESPONSES,
    tags=["analysis"],
)
def analyse(req: AnalyseRequest, assessor: Assessor = Depends(get_assessor)) -> Assessment:
    """Analyse a pasted transcript and return the full assessment."""
    try:
        return assessor.analyse_text(req.text, fmt=req.format, source=req.source)
    except Exception as exc:
        raise _handle(exc) from exc


@app.post(
    "/analyse/file",
    response_model=Assessment,
    responses=_COMMON_RESPONSES,
    tags=["analysis"],
)
async def analyse_file(
    file: UploadFile = File(..., description="UTF-8 text export (.txt)"),
    format: str | None = Form(default=None, description="Parser id; omit to auto-detect"),
    assessor: Assessor = Depends(get_assessor),
) -> Assessment:
    """Analyse an uploaded ``.txt`` export (max 2 MiB)."""
    try:
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"file exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB limit",
            )
        source = file.filename or "<upload>"
        return assessor.analyse_bytes(data, fmt=format or None, source=source)
    except Exception as exc:
        raise _handle(exc) from exc


@app.post(
    "/analyse/stream",
    response_class=PlainTextResponse,
    responses={**_COMMON_RESPONSES, 200: {"content": {"text/markdown": {}}}},
    tags=["analysis"],
)
def analyse_stream(req: AnalyseRequest, assessor: Assessor = Depends(get_assessor)) -> PlainTextResponse:
    """Analyse text and return the markdown report directly.

    The web demo uses this to paint the report without a second round-trip for
    rendering.
    """
    try:
        assessment = assessor.analyse_text(req.text, fmt=req.format, source=req.source)
        body = assessor.render_markdown(assessment)
    except Exception as exc:
        raise _handle(exc) from exc
    return PlainTextResponse(content=body, media_type="text/markdown; charset=utf-8")


__all__ = ["MAX_UPLOAD_BYTES", "Assessor", "app", "get_assessor"]
