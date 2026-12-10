"""Coverage for quota snapshots, session budgeting and recovery."""

from __future__ import annotations

import threading
from datetime import timedelta
from pathlib import Path

import httpx
import pytest

from src.manager import ProviderManager
from src.quota import fetch_quota
from src.session import SessionController, SessionError
from src.store import SessionStore, now_utc


def test_quota_distinguishes_used_reserved_and_unknown(tmp_path: Path, monkeypatch) -> None:
    def post(*args, **kwargs):
        return httpx.Response(200, json={"gpuQuota": {"timeUsed": "3600.5s", "timeReserved": "1800s",
                                                    "totalTimeAllowed": "108000s"},
                                        "quotaRefreshTime": "2026-12-12T00:00:00Z"})
    monkeypatch.setattr(httpx, "post", post)
    quota = fetch_quota({"Authorization": "Bearer example"}, None)
    assert quota["available"] is True
    assert quota["used_hours"] == pytest.approx(3600.5 / 3600)
    assert quota["reserved_hours"] == 0.5
    assert quota["remaining_hours"] == pytest.approx((108000 - 3600.5 - 1800) / 3600)
    assert quota["reset_at"] == "2026-12-12T00:00:00Z"


def test_quota_failure_and_missing_fields_are_not_zero(monkeypatch) -> None:
    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: httpx.Response(200, json={"gpuQuota": {"timeUsed": "bad"}}))
    assert fetch_quota({"Authorization": "Bearer example"}, None)["available"] is False
    assert fetch_quota({}, None)["available"] is False


def test_rolling_budget_clips_old_sessions_and_counts_unconfirmed(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "state.sqlite")
    started = (now_utc() - timedelta(days=8)).isoformat()
    session = store.begin_session(started)
    store.update_session(session, "stop_unconfirmed")
    assert store.app_hours() == pytest.approx(168, abs=0.01)


def test_budget_blocks_start_without_explicit_override(tmp_path: Path, monkeypatch) -> None:
    store = SessionStore(tmp_path / "state.sqlite")
    session = store.begin_session((now_utc() - timedelta(hours=2)).isoformat())
    store.update_session(session, "stopped", ended=True, confirmed=True)
    store.save_settings({"weekly_budget_hours": 1, "block_at_budget": True})
    manager = ProviderManager(tmp_path / "providers.json")
    monkeypatch.setattr(manager, "has_kaggle_creds", lambda: True)
    monkeypatch.setattr(manager, "boot_kaggle", lambda **kwargs: {"ok": False, "detail": "test"})
    controller = SessionController(manager, store)
    with pytest.raises(SessionError, match="budget"):
        controller.start()
    controller.start(override_budget=True)
    controller.boot_thread.join(timeout=2)
    assert controller.state == "needs_attention"


def test_duplicate_start_does_not_launch_twice(tmp_path: Path, monkeypatch) -> None:
    store = SessionStore(tmp_path / "state.sqlite")
    manager = ProviderManager(tmp_path / "providers.json")
    monkeypatch.setattr(manager, "has_kaggle_creds", lambda: True)
    started, release = threading.Event(), threading.Event()
    calls = []
    def boot(**kwargs):
        calls.append(1)
        started.set()
        release.wait(2)
        return {"ok": False, "detail": "test"}
    monkeypatch.setattr(manager, "boot_kaggle", boot)
    controller = SessionController(manager, store)
    controller.start()
    assert started.wait(1)
    controller.start()
    release.set()
    controller.boot_thread.join(timeout=2)
    assert len(calls) == 1


def test_separate_controllers_share_a_start_lease(tmp_path: Path, monkeypatch) -> None:
    store1, store2 = SessionStore(tmp_path / "state.sqlite"), SessionStore(tmp_path / "state.sqlite")
    manager = ProviderManager(tmp_path / "providers.json")
    monkeypatch.setattr(manager, "has_kaggle_creds", lambda: True)
    started, release = threading.Event(), threading.Event()
    def boot(**kwargs):
        started.set()
        release.wait(2)
        return {"ok": False, "detail": "test"}
    monkeypatch.setattr(manager, "boot_kaggle", boot)
    first, second = SessionController(manager, store1), SessionController(manager, store2)
    first.start()
    assert started.wait(1)
    with pytest.raises(SessionError, match="Another app instance"):
        second.start()
    release.set()
    first.boot_thread.join(timeout=2)
    assert store2.acquire_start_lease("new-owner", now_utc().timestamp())


def test_existing_kaggle_run_is_reconnected_without_pushing(tmp_path: Path, monkeypatch) -> None:
    manager = ProviderManager(tmp_path / "providers.json")
    monkeypatch.setattr(manager, "has_kaggle_creds", lambda: True)
    monkeypatch.setattr(manager, "kernel_status", lambda: {"state": "RUNNING"})
    monkeypatch.setattr(manager, "check_health", lambda ep, **kwargs: bool(ep))
    def sync(_datasets=None):
        manager.register_endpoint({"provider": "kaggle", "base_url": "https://running.test/v1", "api_key": "x", "model": "m"})
        return {"kaggle": {"ok": True}}
    monkeypatch.setattr(manager, "sync_from_kaggle", sync)
    monkeypatch.setattr(manager, "push_kaggle_kernel", lambda *args: pytest.fail("must not push while already running"))
    assert manager.boot_kaggle(timeout_seconds=1)["ok"] is True


def test_unknown_remote_status_does_not_push(tmp_path: Path, monkeypatch) -> None:
    manager = ProviderManager(tmp_path / "providers.json")
    monkeypatch.setattr(manager, "has_kaggle_creds", lambda: True)
    monkeypatch.setattr(manager, "kernel_status", lambda: {"state": "UNKNOWN", "detail": "offline"})
    monkeypatch.setattr(manager, "sync_from_kaggle", lambda: {})
    monkeypatch.setattr(manager, "push_kaggle_kernel", lambda *args: pytest.fail("must not push when status is unknown"))
    assert manager.boot_kaggle(timeout_seconds=1)["uncertain"] is True


def test_queue_timeout_has_an_actionable_message(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace
    import src.manager as manager_module
    manager = ProviderManager(tmp_path / "providers.json")
    monkeypatch.setattr(manager, "has_kaggle_creds", lambda: True)
    states = iter([{"state": "NOT_FOUND"}, {"state": "QUEUED"}])
    monkeypatch.setattr(manager, "kernel_status", lambda: next(states))
    monkeypatch.setattr(manager, "push_kaggle_kernel", lambda *args: {"ok": True})
    monkeypatch.setattr(manager, "sync_from_kaggle", lambda *args: {})
    clock = iter([0.0, 0.0, 2.0])
    monkeypatch.setattr(manager_module, "time", SimpleNamespace(monotonic=lambda: next(clock), sleep=lambda _: None))
    stages = []
    result = manager.boot_kaggle(timeout_seconds=1, on_stage=stages.append)
    assert result["uncertain"] is True
    assert "waiting for a GPU" in result["detail"]
    assert "Queued for a Kaggle GPU" in stages


def test_old_failure_status_after_submission_is_not_mistaken_for_new_failure(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace
    import src.manager as manager_module
    manager = ProviderManager(tmp_path / "providers.json")
    monkeypatch.setattr(manager, "has_kaggle_creds", lambda: True)
    states = iter([{"state": "ERROR"}, {"state": "ERROR"}, {"state": "QUEUED"}])
    monkeypatch.setattr(manager, "kernel_status", lambda: next(states))
    monkeypatch.setattr(manager, "push_kaggle_kernel", lambda *args: {"ok": True})
    count = []
    def sync(*args):
        count.append(1)
        if len(count) == 3:
            manager.register_endpoint({"provider": "kaggle", "base_url": "https://ready.test/v1", "api_key": "x", "model": "m", "started_at": "new"})
            return {"kaggle": {"ok": True}}
        return {}
    monkeypatch.setattr(manager, "sync_from_kaggle", sync)
    monkeypatch.setattr(manager, "check_health", lambda ep, **kwargs: bool(ep))
    monkeypatch.setattr(manager_module, "time", SimpleNamespace(monotonic=lambda: 0.0, sleep=lambda _: None))
    assert manager.boot_kaggle(timeout_seconds=1)["ok"] is True


@pytest.mark.parametrize(("raw", "expected"), [
    ("cancelAcknowledged", "CANCEL_ACKNOWLEDGED"), ("cancelRequested", "CANCEL_REQUESTED"),
    ("newScript", "NEW_SCRIPT"), ("running", "RUNNING"),
])
def test_kaggle_status_normalizes_api_enum_spellings(tmp_path: Path, monkeypatch, raw: str, expected: str) -> None:
    manager = ProviderManager(tmp_path / "providers.json")
    monkeypatch.setenv("KAGGLE_USERNAME", "alice")
    monkeypatch.delenv("KAGGLE_KERNEL_REF", raising=False)
    monkeypatch.setattr(manager, "_kaggle_auth", lambda: ({"Authorization": "Bearer example"}, None))
    monkeypatch.setattr(httpx, "get", lambda *args, **kwargs: httpx.Response(200, json={"status": raw}))
    assert manager.kernel_status()["state"] == expected


def test_recovery_rediscovers_endpoint_without_starting_notebook(tmp_path: Path, monkeypatch) -> None:
    store = SessionStore(tmp_path / "state.sqlite")
    store.begin_session()
    manager = ProviderManager(tmp_path / "providers.json")
    manager.register_endpoint({"provider": "kaggle", "base_url": "https://old.test/v1", "api_key": "x", "model": "m"})
    monkeypatch.setattr(manager, "check_health", lambda ep, **kwargs: "new.test" in ep.get("base_url", ""))
    def sync():
        manager.register_endpoint({"provider": "kaggle", "base_url": "https://new.test/v1", "api_key": "x", "model": "m"})
        return {"kaggle": {"ok": True}}
    monkeypatch.setattr(manager, "sync_from_kaggle", sync)
    controller = SessionController(manager, store)
    controller.poll()
    assert controller.state == "ready"
    assert controller.detail == "Connection restored."


def test_unconfirmed_stop_is_not_treated_as_success_on_recovery(tmp_path: Path, monkeypatch) -> None:
    store = SessionStore(tmp_path / "state.sqlite")
    session = store.begin_session()
    store.update_session(session, "stop_unconfirmed")
    manager = ProviderManager(tmp_path / "providers.json")
    manager.register_endpoint({"provider": "kaggle", "base_url": "https://online.test/v1", "api_key": "x", "model": "m"})
    monkeypatch.setattr(manager, "check_health", lambda *args, **kwargs: True)
    controller = SessionController(manager, store)
    controller.poll()
    assert controller.state == "needs_attention"
    assert store.active_session()["status"] == "stop_unconfirmed"
    with pytest.raises(SessionError, match="unconfirmed"):
        controller.start()


def test_budget_shutdown_waits_for_active_request(tmp_path: Path, monkeypatch) -> None:
    store = SessionStore(tmp_path / "state.sqlite")
    store.save_settings({"stop_at_budget": True, "weekly_budget_hours": 1})
    store.begin_session((now_utc() - timedelta(hours=2)).isoformat())
    manager = ProviderManager(tmp_path / "providers.json")
    manager.register_endpoint({"provider": "kaggle", "base_url": "https://online.test/v1", "api_key": "x", "model": "m"})
    monkeypatch.setattr(manager, "check_health", lambda *args, **kwargs: True)
    controller = SessionController(manager, store)
    controller.request_started()
    calls = []
    monkeypatch.setattr(controller, "stop", lambda: calls.append("stop"))
    controller.poll()
    assert calls == []
    controller.request_finished()
    controller.poll()
    assert calls == ["stop"]


def test_request_starting_during_health_check_prevents_budget_stop(tmp_path: Path, monkeypatch) -> None:
    store = SessionStore(tmp_path / "state.sqlite")
    store.save_settings({"stop_at_budget": True, "weekly_budget_hours": 1})
    store.begin_session((now_utc() - timedelta(hours=2)).isoformat())
    manager = ProviderManager(tmp_path / "providers.json")
    manager.register_endpoint({"provider": "kaggle", "base_url": "https://online.test/v1", "api_key": "x", "model": "m"})
    controller = SessionController(manager, store)
    monkeypatch.setattr(manager, "check_health", lambda *args, **kwargs: (controller.request_started() or True))
    calls = []
    monkeypatch.setattr(controller, "stop", lambda: calls.append("stop"))
    controller.poll()
    assert calls == []


def test_ambiguous_submission_is_not_closed_using_old_terminal_status(tmp_path: Path, monkeypatch) -> None:
    store = SessionStore(tmp_path / "state.sqlite")
    session = store.begin_session()
    store.update_session(session, "stop_ambiguous")
    manager = ProviderManager(tmp_path / "providers.json")
    monkeypatch.setattr(manager, "sync_from_kaggle", lambda: {})
    monkeypatch.setattr(manager, "kernel_status", lambda: {"state": "COMPLETE"})
    controller = SessionController(manager, store)
    controller.poll()
    assert controller.state == "needs_attention"
    assert store.active_session()["status"] == "stop_ambiguous"
    controller.confirm_stopped()
    assert controller.state == "stopped" and store.active_session() is None
    assert store.dashboard()["recent_sessions"][0]["status"] == "user_confirmed_stop"


def test_recovery_has_a_retry_limit_until_user_retries(tmp_path: Path, monkeypatch) -> None:
    store = SessionStore(tmp_path / "state.sqlite")
    store.begin_session()
    manager = ProviderManager(tmp_path / "providers.json")
    calls = []
    monkeypatch.setattr(manager, "sync_from_kaggle", lambda: calls.append(1))
    monkeypatch.setattr(manager, "kernel_status", lambda: {"state": "UNKNOWN"})
    controller = SessionController(manager, store)
    for _ in range(8):
        controller._next_recovery = 0
        controller.poll()
    assert len(calls) == 5
    assert controller.state == "needs_attention"
