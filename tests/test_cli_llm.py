"""Tests for the `--llm` CLI flag.

The audit found the LLM layer was unreachable: documented in the README, but no
entry point ever called it. These tests pin the wiring, including the
unconfigured path, which must degrade instead of failing.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from era import cli

CHAT = """2026-03-01 10:00:00 我
关于下周的合作方案，我整理了三版，你方便看看吗

2026-03-01 10:05:00 小林
好的，我下午看一下，谢谢

2026-03-01 10:08:00 我
如果有不清楚的地方随时问我

2026-03-01 10:12:00 小林
收到，看完给你反馈
"""


@pytest.fixture
def chat_file(tmp_path: Path) -> Path:
    p = tmp_path / "chat.txt"
    p.write_text(CHAT, encoding="utf-8")
    return p


def test_llm_flag_degrades_cleanly_when_unconfigured(
    chat_file: Path, monkeypatch, capsys
) -> None:
    monkeypatch.delenv("ERA_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("ERA_LLM_API_KEY", raising=False)

    code = cli.main(["analyse", str(chat_file), "--llm"])

    assert code == 0
    err = capsys.readouterr().err
    assert "ERA_LLM_PROVIDER" in err  # tells the user why nothing happened
    assert "llm status: skipped" in err


def test_llm_flag_uses_the_injected_client(chat_file: Path, monkeypatch) -> None:
    """Prove the flag actually routes through `analyse_with_llm`."""
    called = {"n": 0}

    def fake_from_env():
        called["n"] += 1
        return None

    monkeypatch.setattr("era.llm.providers.from_env", fake_from_env)
    code = cli.main(["analyse", str(chat_file), "--llm"])

    assert code == 0
    assert called["n"] == 1


def test_without_flag_the_llm_module_is_not_touched(chat_file: Path, monkeypatch) -> None:
    def boom():
        raise AssertionError("from_env must not be called without --llm")

    monkeypatch.setattr("era.llm.providers.from_env", boom)
    assert cli.main(["analyse", str(chat_file)]) == 0
