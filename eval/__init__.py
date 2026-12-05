"""Evaluation layer: labeled benchmark, metrics, harness, baselines, reports.

Import ``eval.metrics`` for pure metric functions. Everything is stdlib-only
and independent of the analysis pipeline, so it can be audited and run in
isolation.
"""

from __future__ import annotations

__all__ = ["baselines", "harness", "metrics", "report"]
