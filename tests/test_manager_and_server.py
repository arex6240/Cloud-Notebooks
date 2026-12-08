"""Tests for ProviderManager and FastAPI provider backend."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from src.manager import ProviderManager
from src.server import create_app


def _make_client(tmp_path: Path, monkeypatch, handlers: dict) -> tuple[TestClient, ProviderManager]:
    providers_file = tmp_path / "providers.json"
    mgr = ProviderManager(providers_file)

    def fake_get(url: str, headers=None, timeout=5.0):
        return handlers["get"](url)

    def fake_post(url: str, headers=None, json=None, timeout=10.0):
        return handlers["post"](url, json)

    class FakeStream:
        def __init__(self, url: str, json_body):
            self.url = url
            self.json_body = json_body
            self.status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def iter_lines(self):
            yield 'data: {"choices":[{"delta":{"content":"Hello"}}]}'
            yield 'data: {"choices":[{"delta":{"content":" world"}}]}'
            yield "data: [DONE]"

    monkeypatch.setattr(httpx, "get", fake_get)
    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setattr(httpx, "stream", lambda method, url, json=None, headers=None, timeout=180.0: FakeStream(url, json))

    app = create_app(mgr)
    return TestClient(app), mgr


def _resp(status: int, data: dict | None = None) -> httpx.Response:
    return httpx.Response(status_code=status, json=data or {})


def test_register_preserves_kaggle_default_and_status(tmp_path: Path, monkeypatch) -> None:
    online = {"kaggle": False, "colab": True}
    client, _ = _make_client(
        tmp_path,
        monkeypatch,
        {
            "get": lambda u: _resp(200 if ("kaggle" in u and online["kaggle"]) or ("colab" in u and online["colab"]) else 503),
            "post": lambda u, j: _resp(404),
        },
    )

    r1 = client.post("/providers/kaggle/register", json={"base_url": "https://kaggle.test/v1", "api_key": "k1"})
    assert r1.status_code == 200
    assert r1.json()["default"] == "kaggle"

    r2 = client.post("/providers/colab/register", json={"base_url": "https://colab.test/v1", "api_key": "c1"})
    assert r2.status_code == 200
    assert r2.json()["default"] == "kaggle"
    assert r2.json()["active"] == "kaggle"

    st = client.get("/status").json()
    assert st["default"] == "kaggle"
    assert st["active"] == "kaggle"
    assert st["providers"]["kaggle"]["online"] is False
    assert st["providers"]["colab"]["online"] is True


def test_exclusive_switch_blocks_when_other_stays_online(tmp_path: Path, monkeypatch) -> None:
    client, _ = _make_client(
        tmp_path,
        monkeypatch,
        {
            "get": lambda u: _resp(200),
            "post": lambda u, j: _resp(404),  # /admin/shutdown unsupported
        },
    )
    client.post("/providers/kaggle/register", json={"base_url": "https://kaggle.test/v1", "api_key": "k1"})
    client.post("/providers/colab/register", json={"base_url": "https://colab.test/v1", "api_key": "c1"})

    blocked = client.post("/switch", json={"provider": "colab", "strict": True})
    assert blocked.status_code == 409
    assert "still ONLINE" in blocked.json()["detail"]


def test_exclusive_switch_shuts_down_active_provider_first(tmp_path: Path, monkeypatch) -> None:
    online = {"kaggle": True, "colab": True}

    def handle_get(url: str) -> httpx.Response:
        if "kaggle" in url:
            return _resp(200 if online["kaggle"] else 503)
        return _resp(200 if online["colab"] else 503)

    def handle_post(url: str, body) -> httpx.Response:
        if url.endswith("/admin/shutdown") and "kaggle" in url:
            online["kaggle"] = False
            return _resp(200, {"stopped": True})
        return _resp(200, {"choices": [{"message": {"content": "ok-from-colab"}}]})

    client, _ = _make_client(tmp_path, monkeypatch, {"get": handle_get, "post": handle_post})
    client.post("/providers/kaggle/register", json={"base_url": "https://kaggle.test/v1", "api_key": "k1"})
    client.post("/providers/colab/register", json={"base_url": "https://colab.test/v1", "api_key": "c1"})

    sw = client.post("/switch", json={"provider": "colab", "strict": True})
    assert sw.status_code == 200
    data = sw.json()
    assert data["active"] == "colab"
    assert data["default"] == "kaggle"
    assert data["shutdown"]["kaggle"]["ok"] is True
    assert online["kaggle"] is False

    chat_resp = client.post("/chat", json={"messages": [{"role": "user", "content": "hi"}]})
    assert chat_resp.status_code == 200
    assert chat_resp.json() == {"provider": "colab", "content": "ok-from-colab"}


def test_chat_streaming_and_sync_without_creds(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "empty_home")

    client, _ = _make_client(
        tmp_path,
        monkeypatch,
        {
            "get": lambda u: _resp(200),
            "post": lambda u, j: _resp(200, {"choices": [{"message": {"content": "hi"}}]}),
        },
    )
    client.post("/providers/kaggle/register", json={"base_url": "https://kaggle.test/v1", "api_key": "k1"})

    sync = client.post("/sync")
    assert sync.status_code == 200
    assert sync.json()["error"]["ok"] is False

    stream_resp = client.post(
        "/chat",
        json={"messages": [{"role": "user", "content": "stream"}], "stream": True},
    )
    assert stream_resp.status_code == 200
    assert "Hello" in stream_resp.text
    assert "[DONE]" in stream_resp.text


def test_web_ui_routes_served(tmp_path: Path, monkeypatch) -> None:
    client, _ = _make_client(
        tmp_path,
        monkeypatch,
        {"get": lambda u: _resp(503), "post": lambda u, j: _resp(503)},
    )
    root = client.get("/")
    assert root.status_code == 200
    assert "Private Qwen3-14B" in root.text
    assert "katex" in root.text.lower()

    js = client.get("/static/app.js")
    assert js.status_code == 200
    assert "renderMathInElement" in js.text

    css = client.get("/static/styles.css")
    assert css.status_code == 200
    assert ".callout-box" in css.text


def test_heartbeat_and_boot_validation(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "empty_home")

    client, _ = _make_client(
        tmp_path,
        monkeypatch,
        {"get": lambda u: _resp(503), "post": lambda u, j: _resp(503)},
    )
    hb = client.post("/heartbeat")
    assert hb.status_code == 200
    assert hb.json()["ok"] is True

    boot_colab = client.post("/boot/colab")
    assert boot_colab.status_code == 400

    boot_kaggle = client.post("/boot/kaggle")
    assert boot_kaggle.status_code == 400
    assert "credentials" in boot_kaggle.json()["detail"].lower()


