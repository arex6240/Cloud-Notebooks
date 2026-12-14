"""Tests for the Kaggle API, local security, and streaming metrics."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from src.manager import ProviderManager
from src.server import create_app
from src.store import SessionStore


def make_client(tmp_path: Path) -> tuple[TestClient, ProviderManager, SessionStore]:
    manager = ProviderManager(tmp_path / "providers.json")
    manager.register_endpoint({"provider": "kaggle", "base_url": "https://test.trycloudflare.com/v1",
                               "api_key": "test-key", "model": "test-model"})
    store = SessionStore(tmp_path / "metrics.sqlite3")
    return TestClient(create_app(manager, store=store), base_url="http://127.0.0.1:8787"), manager, store


class FakeStream:
    def __init__(self, status_code: int = 200, lines: list[str] | None = None):
        self.status_code = status_code
        self.lines = lines or []
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True

    def iter_lines(self):
        yield from self.lines


def test_local_origin_and_host_are_enforced(tmp_path: Path) -> None:
    client, _, _ = make_client(tmp_path)
    assert client.get("/").status_code == 200
    assert client.post("/api/quota/refresh", headers={"Origin": "https://attacker.example"}).status_code == 403
    assert client.get("/api/session", headers={"Host": "attacker.example"}).status_code == 403
    assert client.get("/api/session", headers={"Origin": "http://127.0.0.1:8787"}).status_code == 200
    assert client.get("/static/app.js").status_code == 200


def test_stream_metrics_and_usage_are_recorded(tmp_path: Path, monkeypatch) -> None:
    client, _, store = make_client(tmp_path)
    stream = FakeStream(lines=[
        'data: {"choices":[{"delta":{"content":"Hello"}}]}',
        'data: {"choices":[],"usage":{"completion_tokens":12}}',
        "data: [DONE]",
    ])
    captured = {}
    def fake_stream(method, url, **kwargs):
        captured.update(kwargs["json"])
        return stream
    monkeypatch.setattr(httpx, "stream", fake_stream)
    response = client.post("/chat", json={"messages": [{"role": "user", "content": "private prompt"}], "stream": True})
    assert response.status_code == 200
    assert "Hello" in response.text and "[DONE]" in response.text
    assert captured["stream_options"]["include_usage"] is True
    assert stream.closed
    dashboard = store.dashboard()
    assert dashboard["summary"]["successes"] == 1
    assert dashboard["recent_requests"][0]["output_tokens"] == 12
    assert dashboard["recent_requests"][0]["first_token_seconds"] is not None
    assert "private prompt" not in json.dumps(dashboard)


def test_upstream_error_is_reported_before_stream_headers(tmp_path: Path, monkeypatch) -> None:
    client, _, store = make_client(tmp_path)
    stream = FakeStream(status_code=503)
    monkeypatch.setattr(httpx, "stream", lambda *args, **kwargs: stream)
    response = client.post("/chat", json={"messages": [{"role": "user", "content": "hi"}], "stream": True})
    assert response.status_code == 502
    assert stream.closed
    assert store.dashboard()["summary"]["failures"] == 1


def test_interrupted_stream_is_reported_without_losing_partial_output(tmp_path: Path, monkeypatch) -> None:
    client, _, store = make_client(tmp_path)
    stream = FakeStream(lines=['data: {"choices":[{"delta":{"content":"partial"}}]}'])
    monkeypatch.setattr(httpx, "stream", lambda *args, **kwargs: stream)
    response = client.post("/chat", json={"messages": [{"role": "user", "content": "hi"}], "stream": True})
    assert "partial" in response.text and "Stream ended before completion" in response.text
    assert store.dashboard()["summary"]["failures"] == 1


def test_settings_validation_and_kaggle_only_ui(tmp_path: Path) -> None:
    client, _, _ = make_client(tmp_path)
    settings = {"weekly_budget_hours": 10, "warning_percent": 80, "block_at_budget": True,
                "stop_at_budget": False, "idle_seconds": 600, "max_session_seconds": 3600}
    assert client.post("/api/settings", json=settings).status_code == 200
    assert client.get("/api/session").json()["settings"]["weekly_budget_hours"] == 10
    assert client.post("/api/settings", json={**settings, "max_session_seconds": 0}).status_code == 422
    assert "colab" not in client.get("/").text.lower()
    assert client.post("/switch", json={"provider": "colab"}).status_code == 404


def test_legacy_registry_keeps_kaggle_and_does_not_select_retired_provider(tmp_path: Path) -> None:
    path = tmp_path / "providers.json"
    data = {"default": "kaggle", "active": "colab", "providers": {
        "kaggle": {"base_url": "https://example.test/v1", "api_key": "key", "model": "model"},
        "colab": {"base_url": "https://old.test/v1"},
    }}
    path.write_text(json.dumps(data), encoding="utf-8")
    manager = ProviderManager(path)
    assert manager.resolve_endpoint()[0] == "kaggle"
    assert json.loads(path.read_text(encoding="utf-8")) == data


def test_shutdown_requires_kaggle_confirmation(tmp_path: Path, monkeypatch) -> None:
    _, manager, _ = make_client(tmp_path)
    monkeypatch.setattr(manager, "check_health", lambda *args, **kwargs: False)
    monkeypatch.setattr(manager, "kernel_status", lambda: {"state": "UNKNOWN"})
    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: httpx.Response(202))
    result = manager.shutdown_provider(timeout=0)
    assert result["ok"] is False
    assert "unconfirmed" in result["detail"].lower()
    monkeypatch.setattr(manager, "kernel_status", lambda: {"state": "COMPLETE"})
    assert manager.shutdown_provider(timeout=0)["ok"] is True


def test_pushed_notebook_contains_limits_but_no_local_credentials(tmp_path: Path, monkeypatch) -> None:
    manager = ProviderManager(tmp_path / "providers.json")
    monkeypatch.setenv("KAGGLE_USERNAME", "alice")
    monkeypatch.setenv("KAGGLE_API_TOKEN", "private-local-token")
    captured = {}
    def post(_url, **kwargs):
        captured.update(kwargs["json"])
        return httpx.Response(200, json={})
    monkeypatch.setattr(httpx, "post", post)
    assert manager.push_kaggle_kernel({"idle_seconds": 120, "max_session_seconds": 900})["ok"]
    notebook = json.loads(captured["text"])
    injected = "".join(notebook["cells"][0]["source"])
    assert "'CLOUD_IDLE_TIMEOUT_SECONDS': '120'" in injected
    assert "'CLOUD_MAX_SESSION_SECONDS': '900'" in injected
    assert "private-local-token" not in captured["text"]
    compile(injected, "runtime settings", "exec")


def test_kaggle_application_error_is_not_treated_as_success(tmp_path: Path, monkeypatch) -> None:
    manager = ProviderManager(tmp_path / "providers.json")
    monkeypatch.setenv("KAGGLE_USERNAME", "alice")
    monkeypatch.setenv("KAGGLE_API_TOKEN", "private-local-token")
    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: httpx.Response(200, json={"error": "bad input"}))
    assert manager.push_kaggle_kernel()["ok"] is False


def test_sync_notebook_endpoint_uses_quick_save(tmp_path: Path, monkeypatch) -> None:
    client, _, _ = make_client(tmp_path)
    monkeypatch.setenv("KAGGLE_USERNAME", "alice")
    monkeypatch.setenv("KAGGLE_API_TOKEN", "private-local-token")
    captured = {}

    def post(_url, **kwargs):
        captured.update(kwargs["json"])
        return httpx.Response(200, json={})

    monkeypatch.setattr(httpx, "post", post)
    resp = client.post("/api/notebook/sync")
    assert resp.status_code == 200
    assert resp.json()["ok"] is True
    assert captured["kernelExecutionType"] == "QuickSave"


def test_modal_provider_endpoint_registration_boot_and_chat(tmp_path: Path, monkeypatch) -> None:
    client, manager, _ = make_client(tmp_path)
    assert client.post("/api/endpoint", json={
        "provider": "modal",
        "base_url": "https://ws--cloud-notebooks-llm-modelserver-web.modal.run/v1",
        "api_key": "sk-modal-test",
    }).status_code == 200
    assert client.post("/api/settings", json={
        "provider": "modal",
        "weekly_budget_hours": 10,
        "warning_percent": 80,
        "block_at_budget": True,
        "stop_at_budget": False,
        "idle_seconds": 900,
        "max_session_seconds": 3600,
    }).status_code == 200
    snap = client.get("/api/session").json()
    assert snap["provider"] == "modal"
    assert snap["credentials_configured"] is True

    monkeypatch.setattr(manager, "check_health", lambda ep, timeout=5.0: ep.get("base_url", "").startswith("https://ws--"))
    boot_res = manager.boot_modal()
    assert boot_res["ok"] is True

    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: httpx.Response(200, json={
        "choices": [{"message": {"content": "modal ok"}}]
    }))
    chat = client.post("/chat", json={"messages": [{"role": "user", "content": "hi"}], "stream": False})
    assert chat.status_code == 200
    assert chat.json() == {"provider": "modal", "content": "modal ok"}

    # Verify Modal CLI container stop is invoked when modal CLI reports an active container.
    import src.manager as mgr_mod
    stop_calls = []
    monkeypatch.setattr(mgr_mod.shutil, "which", lambda name: "modal" if name == "modal" else None)

    def fake_run(cmd, **_kwargs):
        stop_calls.append(cmd)
        if cmd[1:4] == ["container", "list", "--json"]:
            return type("R", (), {"returncode": 0, "stdout": json.dumps([
                {"container_id": "ta-123", "app_name": "cloud-notebooks-llm"},
                {"container_id": "ta-other", "app_name": "other-app"},
            ])})()
        return type("R", (), {"returncode": 0, "stdout": ""})()

    monkeypatch.setattr(mgr_mod.subprocess, "run", fake_run)
    res = manager.shutdown_provider("modal")
    assert res["ok"] is True
    assert "ta-123" in res["detail"]
    assert ["modal", "container", "stop", "-y", "ta-123"] in stop_calls
    assert ["modal", "container", "stop", "-y", "ta-other"] not in stop_calls

    # Stopped Modal session must not be health-polled (which would trigger a cold start).
    called = []
    monkeypatch.setattr(manager, "check_health", lambda *_args, **_kwargs: called.append(True) or False)
    client.app.state.controller.poll()
    assert called == []


@pytest.mark.parametrize("stop_failure", ["nonzero", "timeout", "partial", "unavailable", "blank-list"])
def test_modal_failed_stop_remains_unconfirmed(tmp_path: Path, monkeypatch, stop_failure: str) -> None:
    client, manager, store = make_client(tmp_path)
    controller = client.app.state.controller
    store.save_settings({"provider": "modal"})
    manager.register_endpoint({"provider": "modal", "base_url": "https://test.modal.run/v1",
                               "api_key": "test-key", "model": "test-model"})
    store.begin_session()
    monkeypatch.setattr(controller, "refresh_quota", lambda: None)
    import src.manager as mgr_mod

    monkeypatch.setattr(mgr_mod.shutil, "which", lambda _: None if stop_failure == "unavailable" else "modal")
    health_calls = []
    monkeypatch.setattr(manager, "check_health", lambda *args, **kwargs: health_calls.append(True) or False)
    shutdown_calls = []
    monkeypatch.setattr(httpx, "post", lambda url, **kwargs: shutdown_calls.append(url) or httpx.Response(200))

    def fake_run(cmd, **_kwargs):
        if cmd[2] == "list":
            if stop_failure == "blank-list":
                return subprocess.CompletedProcess(cmd, 0, stdout="")
            ids = ["ta-failed", "ta-stopped"] if stop_failure == "partial" else ["ta-failed"]
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps([
                {"container_id": cid, "app_name": "cloud-notebooks-llm"} for cid in ids
            ]))
        if stop_failure == "timeout":
            raise subprocess.TimeoutExpired(cmd, 20)
        return subprocess.CompletedProcess(cmd, 1 if cmd[-1] == "ta-failed" else 0)

    monkeypatch.setattr(mgr_mod.subprocess, "run", fake_run)
    response = client.post("/api/session/stop")
    assert response.status_code == 200
    for _ in range(100):
        snapshot = client.get("/api/session").json()
        if snapshot["state"] != "stopping":
            break
        time.sleep(0.01)

    assert snapshot["state"] == "needs_attention"
    assert snapshot["stop_requested"] is True
    assert snapshot["session"]["status"] == "stop_unconfirmed"
    assert "Modal" in snapshot["detail"]
    used_fallback = stop_failure in {"unavailable", "blank-list"}
    assert shutdown_calls == (["https://test.modal.run/admin/shutdown"] if used_fallback else [])
    controller.poll()
    restarted = type(controller)(manager, store)
    restarted.poll()
    assert restarted.snapshot()["state"] == "needs_attention"
    assert health_calls == []
    assert store.active_session()["status"] == "stop_unconfirmed"
    assert client.post("/api/session/start").status_code == 409

    # A fresh CLI listing with no matching container can confirm a retry.
    monkeypatch.setattr(mgr_mod.shutil, "which", lambda _: "modal")
    monkeypatch.setattr(mgr_mod.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(
        cmd, 0, stdout='[{"container_id":"ta-other","app_name":"other-app"}]'
    ))
    controller._stop()
    assert controller.snapshot()["state"] == "stopped"
    assert store.active_session() is None
