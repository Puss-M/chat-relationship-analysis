
# Chinese punctuation, exactly as a real WeChat export would.
"""Tests for the ERA HTTP API.

The API module itself must import cleanly even while the analysis core
(``era.ingest.registry``, ``era.features``, ``era.scoring``) is being written in
parallel. These tests therefore split into two groups:

* transport tests (``/health``, ``/formats``, ``/schema``, request validation)
  that must pass today, and
* analysis tests that :func:`pytest.skip` when :func:`_core_ready` is false.

A missing core must never abort collection, so every import of the pipeline
happens inside a helper rather than at module scope.
"""

from __future__ import annotations

import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("fastapi.testclient")

from fastapi.testclient import TestClient  # noqa: E402

from era.api.app import app  # noqa: E402


def _core_ready() -> bool:
    """True when the full analysis pipeline can be imported and used.

    Kept as a function (not a module flag) so a test session that starts before
    the core lands is still honest per-test rather than frozen at collection.
    """
    try:
        from era import pipeline  # noqa: F401
        from era.ingest import registry  # noqa: F401
        from era.report.render import render  # noqa: F401
    except Exception:
        return False
    return True


# A short WeChat-style export: timestamp + speaker on one line, message after.
# Four turns is the pipeline's absolute minimum, so this is deliberately small
# while still being a genuine parseable transcript.
WECHAT_TRANSCRIPT = """\
2026-03-02 21:04:11 林小满
今天那道题我卡了好久，你在吗

2026-03-02 21:09:33 我
在的，哪一步

2026-03-02 21:10:02 林小满
就是第二问的辅助线，感觉怎么画都不对

2026-03-02 21:12:40 我
你把题拍给我看看

2026-03-02 21:13:15 林小满
[图片]

2026-03-02 21:20:01 我
哦这里要延长到圆上，构造等腰，你再试

2026-03-02 21:21:30 林小满
啊啊啊真的可以了！你也太强了吧
"""


@pytest.fixture(scope="session")
def client() -> TestClient:
    """Session-scoped client; the app is stateless so reuse is safe."""
    return TestClient(app)


# --------------------------------------------------------------------------- #
# Transport / metadata — must pass regardless of core readiness.
# --------------------------------------------------------------------------- #


def test_health(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["version"]
    assert isinstance(body["formats"], list)


def test_formats(client: TestClient) -> None:
    r = client.get("/formats")
    assert r.status_code == 200
    body = r.json()
    assert isinstance(body, list)
    for item in body:
        assert set(item) == {"fmt", "description"}


def test_schema(client: TestClient) -> None:
    r = client.get("/schema")
    assert r.status_code == 200
    body = r.json()
    assert isinstance(body, dict)
    assert "properties" in body
    assert "label" in body["properties"]


# --------------------------------------------------------------------------- #
# Request validation — also core-independent (FastAPI rejects before handlers).
# --------------------------------------------------------------------------- #


def test_analyse_empty_text_is_422(client: TestClient) -> None:
    r = client.post("/analyse", json={"text": ""})
    assert r.status_code == 422
    assert r.json().get("detail")


def test_analyse_blank_text_is_422(client: TestClient) -> None:
    r = client.post("/analyse", json={"text": "   \n\t "})
    assert r.status_code == 422
    assert r.json().get("detail")


def test_analyse_missing_text_is_422(client: TestClient) -> None:
    r = client.post("/analyse", json={"format": "wechat"})
    assert r.status_code == 422


def test_analyse_unknown_field_is_422(client: TestClient) -> None:
    r = client.post("/analyse", json={"text": "hi there", "bogus": 1})
    assert r.status_code == 422


# --------------------------------------------------------------------------- #
# Analysis — needs the deterministic core.
# --------------------------------------------------------------------------- #


def test_analyse_real_transcript(client: TestClient) -> None:
    if not _core_ready():
        pytest.skip("core not ready")
    r = client.post(
        "/analyse",
        json={"text": WECHAT_TRANSCRIPT, "format": "wechat", "source": "unit-test"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["label"]
    assert "scorecard" in body
    assert set(body["scorecard"]["scores"]) == {
        "双向主动性",
        "情绪支持对等度",
        "现实推进度",
        "边界跨越度",
        "交换失衡风险",
    }
    assert body["source"] == "unit-test"
    assert 0.0 <= body["overall_confidence"] <= 1.0


def test_analyse_garbage_text_errors_cleanly(client: TestClient) -> None:
    """Nonsense input must produce a 4xx/5xx with a detail, never a traceback."""
    r = client.post("/analyse", json={"text": "\x00\x01 not a chat at all \x02" * 3})
    assert r.status_code in {422, 500}
    detail = r.json().get("detail")
    assert detail
    assert "Traceback" not in str(detail)


def test_analyse_file_upload(client: TestClient) -> None:
    if not _core_ready():
        pytest.skip("core not ready")
    files = {"file": ("chat.txt", WECHAT_TRANSCRIPT.encode("utf-8"), "text/plain")}
    r = client.post("/analyse/file", files=files, data={"format": "wechat"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["label"]
    assert body["source"] == "chat.txt"


def test_analyse_file_oversized_is_413(client: TestClient) -> None:
    from era.api.app import MAX_UPLOAD_BYTES

    payload = b"x" * (MAX_UPLOAD_BYTES + 10)
    files = {"file": ("big.txt", payload, "text/plain")}
    r = client.post("/analyse/file", files=files)
    assert r.status_code == 413
    assert r.json().get("detail")


def test_analyse_stream_markdown(client: TestClient) -> None:
    if not _core_ready():
        pytest.skip("core not ready")
    r = client.post(
        "/analyse/stream",
        json={"text": WECHAT_TRANSCRIPT, "format": "wechat"},
    )
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("text/markdown")
    assert "关系分析报告" in r.text


# --------------------------------------------------------------------------- #
# Dependency override — proves get_assessor() is the seam tests can use.
# --------------------------------------------------------------------------- #


def test_health_uses_injected_assessor(client: TestClient) -> None:
    from era.api.app import get_assessor
    from era.api.models import FormatInfo

    class _Stub:
        def formats(self) -> list[FormatInfo]:
            return [FormatInfo(fmt="stub", description="stub format")]

    app.dependency_overrides[get_assessor] = lambda: _Stub()
    try:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["formats"] == ["stub"]
    finally:
        app.dependency_overrides.pop(get_assessor, None)
