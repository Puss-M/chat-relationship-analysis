"""Shared pytest fixtures: paths to the canonical transcript fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

FIXTURE_DIR = Path(__file__).parent / "fixtures"


def _read(name: str) -> str:
    return (FIXTURE_DIR / name).read_text(encoding="utf-8")


@pytest.fixture
def fixture_dir() -> Path:
    return FIXTURE_DIR


@pytest.fixture
def wechat_learning_text() -> str:
    return _read("sample_wechat_learning.txt")


@pytest.fixture
def qq_onesided_text() -> str:
    return _read("sample_qq_onesided.txt")


@pytest.fixture
def whatsapp_ambiguous_text() -> str:
    return _read("sample_whatsapp_ambiguous.txt")


@pytest.fixture
def generic_colleague_text() -> str:
    return _read("sample_generic_colleague.txt")
