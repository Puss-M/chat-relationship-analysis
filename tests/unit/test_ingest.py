"""Tests for the ingest layer: format detection, parsing, and reports."""

from __future__ import annotations

import pytest

from era.ingest.base import ParseError, detect
from era.ingest.parsers.generic import GenericPipeParser
from era.ingest.parsers.qq import QQParser
from era.ingest.parsers.wechat import WeChatParser
from era.ingest.parsers.whatsapp import WhatsAppParser
from era.ingest.registry import load_default_parsers
from era.schema import Speaker


@pytest.fixture(autouse=True)
def _registered() -> None:
    load_default_parsers()


# --------------------------------------------------------------------------- #
# Auto-detection on the canonical fixtures
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("fixture_name", "expected_fmt"),
    [
        ("wechat_learning_text", "wechat"),
        ("qq_onesided_text", "qq"),
        ("whatsapp_ambiguous_text", "whatsapp"),
        ("generic_colleague_text", "generic"),
    ],
)
def test_detect_each_fixture(request: pytest.FixtureRequest, fixture_name: str, expected_fmt: str) -> None:
    text = request.getfixturevalue(fixture_name)
    parser, confidence = detect(text)
    assert parser.fmt == expected_fmt
    assert confidence > 0.7


def test_detect_garbage_raises() -> None:
    with pytest.raises(ParseError):
        detect("this is not a chat transcript at all\njust prose\nnothing structured")


# --------------------------------------------------------------------------- #
# Sniff behaviour: own format high, others low
# --------------------------------------------------------------------------- #


def test_sniff_cross_scores(wechat_learning_text: str, qq_onesided_text: str,
                            whatsapp_ambiguous_text: str, generic_colleague_text: str) -> None:
    parsers = [WeChatParser(), QQParser(), WhatsAppParser(), GenericPipeParser()]
    texts = [wechat_learning_text, qq_onesided_text, whatsapp_ambiguous_text, generic_colleague_text]
    for parser, own_text in zip(parsers, texts, strict=True):
        assert parser.sniff(own_text) > 0.7
        for other_parser, other_text in zip(parsers, texts, strict=True):
            if other_parser is not parser:
                assert parser.sniff(other_text) < 0.3


# --------------------------------------------------------------------------- #
# WeChat
# --------------------------------------------------------------------------- #


def test_wechat_parse(wechat_learning_text: str) -> None:
    chat = WeChatParser().parse(wechat_learning_text, source="wechat.txt")
    assert chat.n_messages == 24
    assert chat.report is not None
    assert chat.report.fmt == "wechat"
    assert chat.report.source == "wechat.txt"
    assert chat.report.messages_parsed == 24
    assert chat.report.participants_seen == 2

    # 我 = owner = A; 林小满 = B.
    a_msgs = chat.by_speaker(Speaker.A)
    b_msgs = chat.by_speaker(Speaker.B)
    assert len(a_msgs) > 0 and len(b_msgs) > 0
    assert a_msgs[0].text == "在的，哪一步"
    assert b_msgs[0].text == "今天那道题我卡了好久，你在吗"

    # Timestamps parsed and monotonic.
    stamps = [m.ts for m in chat.messages if m.ts is not None]
    assert len(stamps) == 24
    assert stamps == sorted(stamps)

    # Attachment placeholder kept as text.
    assert any(m.text == "[图片]" for m in chat.messages)

    assert chat.report.lines_skipped >= 0
    assert 0.0 <= chat.report.skipped_ratio <= 1.0


def test_wechat_multiline_body() -> None:
    text = (
        "2026-01-01 10:00:00 我\n"
        "第一行\n"
        "第二行\n"
        "\n"
        "2026-01-01 10:01:00 小王\n"
        "好的\n"
    )
    chat = WeChatParser().parse(text)
    assert chat.n_messages == 2
    assert chat.messages[0].text == "第一行\n第二行"
    assert chat.messages[0].speaker is Speaker.A
    assert chat.messages[1].speaker is Speaker.B


def test_wechat_requires_two_messages() -> None:
    with pytest.raises(ParseError):
        WeChatParser().parse("2026-01-01 10:00:00 我\n只有一条\n")


# --------------------------------------------------------------------------- #
# QQ
# --------------------------------------------------------------------------- #


def test_qq_parse(qq_onesided_text: str) -> None:
    chat = QQParser().parse(qq_onesided_text, source="qq.txt")
    assert chat.n_messages == 27
    assert chat.report is not None
    assert chat.report.fmt == "qq"
    assert chat.report.participants_seen == 2

    # 我 = A (self marker), 苏岸 = B.
    assert chat.messages[0].speaker is Speaker.B
    assert chat.messages[0].text == "在干嘛呀"
    assert chat.messages[1].speaker is Speaker.A
    assert chat.messages[1].text == "刚下班"

    # First block inherits the 时间 date 2026-04-11; the bare date header flips it.
    assert chat.messages[0].ts is not None
    assert chat.messages[0].ts.date().isoformat() == "2026-04-11"
    assert chat.messages[0].ts.hour == 20 and chat.messages[0].ts.minute == 15

    early = [m for m in chat.messages if m.ts is not None and m.ts.date().isoformat() == "2026-04-11"]
    later = [m for m in chat.messages if m.ts is not None and m.ts.date().isoformat() == "2026-04-12"]
    assert early and later
    assert later[0].ts.hour == 7 and later[0].ts.minute == 40

    assert all(m.ts is not None for m in chat.messages)


def test_qq_no_date_produces_none_ts() -> None:
    text = "=== 聊天记录 ===\n10:00 我: 你好\n10:01 小王: 嗨\n"
    chat = QQParser().parse(text)
    assert chat.n_messages == 2
    assert chat.messages[0].ts is None


# --------------------------------------------------------------------------- #
# WhatsApp
# --------------------------------------------------------------------------- #


def test_whatsapp_parse(whatsapp_ambiguous_text: str) -> None:
    chat = WhatsAppParser().parse(whatsapp_ambiguous_text, source="wa.txt")
    assert chat.n_messages == 22
    assert chat.report is not None
    assert chat.report.fmt == "whatsapp"
    assert chat.report.participants_seen == 2

    # Alex speaks first -> A = Alex, B = Sam.
    assert chat.messages[0].speaker is Speaker.A
    assert chat.messages[0].text == "hey, you around?"
    assert chat.messages[1].speaker is Speaker.B
    assert chat.messages[1].text == "yeah what's up"

    assert all(m.ts is not None for m in chat.messages)
    assert chat.messages[0].ts.month == 11 and chat.messages[0].ts.day == 5
    assert chat.messages[0].ts.hour == 21 and chat.messages[0].ts.minute == 14
    # 12-hour clock: 8:02 AM is morning.
    morning = [m for m in chat.messages if m.text.startswith("morning!")]
    assert morning and morning[0].ts.hour == 8


# --------------------------------------------------------------------------- #
# Generic
# --------------------------------------------------------------------------- #


def test_generic_parse(generic_colleague_text: str) -> None:
    chat = GenericPipeParser().parse(generic_colleague_text, source="gen.txt")
    assert chat.n_messages == 17
    assert chat.report is not None
    assert chat.report.fmt == "generic"
    assert chat.report.participants_seen == 2

    # 我 is a self marker -> A = 我, B = 周牧 (even though 周牧 appears first).
    assert chat.messages[0].speaker is Speaker.B
    assert chat.messages[1].speaker is Speaker.A
    assert chat.messages[0].text.startswith("关于下周的合作方案")
    assert chat.messages[1].text == "好的，我下午看完回复你"

    assert all(m.ts is not None for m in chat.messages)
    assert chat.messages[0].ts.isoformat() == "2026-05-01T10:00:00"


def test_generic_keeps_extra_pipes() -> None:
    text = "2026-01-01 10:00:00 | 我 | a|b|c\n2026-01-01 10:01:00 | 小王 | 收到\n"
    chat = GenericPipeParser().parse(text)
    assert chat.messages[0].text == "a|b|c"


# --------------------------------------------------------------------------- #
# Error handling and report sanity
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("parser_cls", [WeChatParser, QQParser, WhatsAppParser, GenericPipeParser])
def test_garbage_input_raises(parser_cls: type) -> None:
    parser = parser_cls()
    with pytest.raises(ParseError):
        parser.parse("")
    with pytest.raises(ParseError):
        parser.parse("random garbage\nno structure\n")


@pytest.mark.parametrize(
    ("parser_cls", "inline"),
    [
        (WeChatParser, "2026-01-01 10:00:00 我\n你好\n\n2026-01-01 10:01:00 小王\n嗨\n"),
        (QQParser, "=== 聊天记录 ===\n时间: 2026/01/01 10:00:00\n10:00 我: 你好\n10:01 小王: 嗨\n"),
        (WhatsAppParser, "[1/1/2026, 10:00:00 AM] Alex: hi\n[1/1/2026, 10:01:00 AM] Sam: yo\n"),
        (GenericPipeParser, "2026-01-01 10:00:00 | 我 | 你好\n2026-01-01 10:01:00 | 小王 | 嗨\n"),
    ],
)
def test_roundtrip_inline(parser_cls: type, inline: str) -> None:
    parser = parser_cls()
    assert parser.sniff(inline) > 0.0
    chat = parser.parse(inline, source="inline")
    assert chat.n_messages == 2
    assert chat.report is not None
    assert chat.report.fmt == parser.fmt
    assert chat.report.source == "inline"
    assert chat.report.messages_parsed == 2
    assert chat.messages[0].speaker is Speaker.A
    assert chat.messages[1].speaker is Speaker.B
    assert all(m.ts is not None for m in chat.messages)
    assert chat.messages[0].turn == 0 and chat.messages[1].turn == 1


def test_report_counts_sane(wechat_learning_text: str) -> None:
    chat = WeChatParser().parse(wechat_learning_text, source="s")
    report = chat.report
    assert report is not None
    assert report.lines_total > 0
    assert report.messages_parsed + report.lines_skipped == report.lines_total
    assert report.skipped_ratio == round(report.lines_skipped / report.lines_total, 4)


def test_load_default_parsers_idempotent() -> None:
    load_default_parsers()
    load_default_parsers()  # must not raise
    from era.ingest.base import available

    assert set(available()) >= {"wechat", "qq", "whatsapp", "generic"}
