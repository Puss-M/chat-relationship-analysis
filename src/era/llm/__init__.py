"""Optional LLM qualitative layer for ERA.

The layer is additive: it enriches a deterministic
:class:`~era.schema.Assessment` with a narrative and, when configured and
confident enough, a constrained label refinement. It is fully optional and
degrades to the deterministic result when no client is configured.

Typical use::

    from era.llm import analyse_with_llm, from_env, LLMSettings

    client = from_env()  # None when ERA_LLM_* is unset
    assessment, meta = analyse_with_llm(text, client, settings=LLMSettings())
"""

from __future__ import annotations

from era.llm.base import (
    ExtractionParseError,
    LLMClient,
    LLMError,
    extract_json,
)
from era.llm.enrich import LLMSettings, analyse_with_llm, enrich_assessment
from era.llm.prompts import SYSTEM_PROMPT, build_analysis_prompt, build_excerpt
from era.llm.providers import AnthropicClient, OpenAICompatibleClient, from_env

__all__ = [
    "SYSTEM_PROMPT",
    "AnthropicClient",
    "ExtractionParseError",
    "LLMClient",
    "LLMError",
    "LLMSettings",
    "OpenAICompatibleClient",
    "analyse_with_llm",
    "build_analysis_prompt",
    "build_excerpt",
    "enrich_assessment",
    "extract_json",
    "from_env",
]
