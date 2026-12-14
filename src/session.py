"""Coordinate a single Kaggle session, recovery, and local usage accounting."""

from __future__ import annotations

import threading
import time
import uuid
from typing import Any

from src.manager import ProviderManager, _kaggle_kernel_ref
from src.quota import fetch_quota
from src.store import SessionStore, now_utc, parse_time

TERMINAL = {"COMPLETE", "COMPLETED", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED", "NOT_FOUND", "NEW_SCRIPT"}


class SessionError(RuntimeError):
    pass


class SessionController:
    def __init__(self, manager: ProviderManager, store: SessionStore) -> None:
        self.manager = manager
        self.store = store
        self.lock = threading.RLock()
        self.cancel = threading.Event()
        self.boot_thread: threading.Thread | None = None
        self.quota_thread: threading.Thread | None = None
        existing = store.active_session()
        self.stop_requested = bool(existing and existing["status"] in {"stop_unconfirmed", "stop_ambiguous"})
        self.state = "recovering" if existing else "stopped"
        self.detail = "Checking the previous session." if self.state == "recovering" else "Ready to start."
        if self.stop_requested and self.active_provider() == "modal":
            self.state, self.detail = "needs_attention", "Modal stop unconfirmed. Verify active containers in Modal."
        self.quota: dict[str, Any] = {"available": False, "error": "Quota has not been checked yet."}
        self.last_activity = time.monotonic()
        self.active_requests = 0
        self._submitted = False
        self._run_seen = False
        self._recovery_attempts = 0
        self._next_recovery = 0.0

    def active_provider(self) -> str:
        provider = str(self.store.settings().get("provider") or "kaggle").lower()
        return provider if provider in {"kaggle", "modal"} else "kaggle"

    def _provider_configured(self, provider: str) -> bool:
        if provider == "modal":
            ep = self.manager.load_registry().get("providers", {}).get("modal", {})
            return bool(ep.get("base_url") and ep.get("api_key"))
        return self.manager.has_kaggle_creds()

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            state, detail, quota, active = self.state, self.detail, dict(self.quota), self.active_requests
        if quota.get("available") and quota.get("checked_at"):
            try:
                quota["stale"] = bool(quota.get("stale") or (now_utc() - parse_time(quota["checked_at"])).total_seconds() > 600)
            except (TypeError, ValueError):
                quota["stale"] = True
        settings = self.store.settings()
        provider = self.active_provider()
        hours = self.store.app_hours()
        budget = settings["weekly_budget_hours"]
        ep = self.manager.load_registry().get("providers", {}).get(provider, {})
        return {
            "provider": provider, "active": provider, "state": state, "detail": detail,
            "credentials_configured": self._provider_configured(provider),
            "modal_endpoint": {"base_url": ep.get("base_url", ""), "has_key": bool(ep.get("api_key"))} if provider == "modal" else None,
            "notebook_url": f"https://www.kaggle.com/code/{_kaggle_kernel_ref()}",
            "session": self.store.active_session(), "active_requests": active, "stop_requested": self.stop_requested,
            "quota": quota, "settings": settings, "app_hours_7d": hours,
            "budget_warning": bool(budget and hours >= budget * settings["warning_percent"] / 100),
        }

    def refresh_quota(self) -> None:
        with self.lock:
            if self.quota_thread and self.quota_thread.is_alive():
                return
            self.quota_thread = threading.Thread(target=self._refresh_quota, daemon=True)
            self.quota_thread.start()

    def _refresh_quota(self) -> None:
        try:
            result = fetch_quota(*self.manager._kaggle_auth())
        except Exception:
            result = {"available": False, "error": "Could not read Kaggle quota."}
        with self.lock:
            if not result.get("available") and self.quota.get("available"):
                self.quota = {**self.quota, "stale": True, "error": result.get("error")}
            else:
                self.quota = result

    def start(self, override_budget: bool = False) -> dict[str, Any]:
        with self.lock:
            if self.state in {"starting", "ready", "stopping"}:
                return {"state": self.state, "detail": self.detail}
            if self.stop_requested and self.store.active_session():
                raise SessionError(f"The previous stop is unconfirmed. Check {self.active_provider().capitalize()} or retry Stop before starting.")
            provider = self.active_provider()
            if not self._provider_configured(provider):
                msg = ("Modal endpoint URL and API key are missing. Configure them in Session settings."
                       if provider == "modal" else "Kaggle credentials are missing. Run the setup command first.")
                raise SessionError(msg)
            settings = self.store.settings()
            hours = self.store.app_hours()
            if settings["block_at_budget"] and hours >= settings["weekly_budget_hours"] and not override_budget:
                raise SessionError("Your local seven-day budget is exhausted. Increase it or explicitly start anyway.")
            lease_owner = uuid.uuid4().hex
            if not self.store.acquire_start_lease(lease_owner, time.time()):
                raise SessionError("Another app instance is already starting the session.")
            self.cancel.clear()
            self.stop_requested = False
            self._submitted = self._run_seen = False
            self._recovery_attempts, self._next_recovery = 0, 0.0
            self.state, self.detail = "starting", (
                "Waking up the Modal GPU container." if provider == "modal" else "Checking Kaggle and any existing session."
            )
            self.boot_thread = threading.Thread(target=self._boot, args=(settings, lease_owner), daemon=True)
            self.boot_thread.start()
            return {"state": self.state, "detail": self.detail}

    def _boot(self, settings: dict[str, Any], lease_owner: str) -> None:
        began = time.monotonic()
        session_id: int | None = None

        def stage(message: str) -> None:
            nonlocal session_id
            with self.lock:
                if "Submitting" in message:
                    self._submitted = True
                if "running" in message.lower() or "queued" in message.lower():
                    self._run_seen = True
                if session_id is None:
                    session_id = self.store.begin_session()
                if self.state != "stopping":
                    self.detail = message

        provider = str(settings.get("provider") or "kaggle").lower()
        try:
            if provider == "modal":
                result = self.manager.boot_modal(on_stage=stage, cancelled=self.cancel.is_set)
            else:
                result = self.manager.boot_kaggle(settings=settings, on_stage=stage, cancelled=self.cancel.is_set)
        except Exception:
            result = {"ok": False, "uncertain": True, "detail": "Could not complete startup; check the provider before retrying."}
        finally:
            self.store.release_start_lease(lease_owner)
        with self.lock:
            if self.state == "stopping":
                return
            if result.get("ok"):
                if session_id is None:
                    ep = self.manager.load_registry().get("providers", {}).get(provider, {})
                    session_id = self.store.begin_session(ep.get("started_at"))
                self.store.update_session(session_id, "ready", boot_seconds=time.monotonic() - began)
                self.state, self.detail = "ready", f"Connected to the {provider.capitalize()} model."
                self.last_activity = time.monotonic()
                self._recovery_attempts, self._next_recovery = 0, 0.0
            else:
                detail = result.get("detail", "Startup failed. Check Kaggle and retry.")
                if session_id and not result.get("uncertain"):
                    self.store.update_session(session_id, "failed", ended=True, confirmed=True)
                elif session_id:
                    self.store.update_session(session_id, "unconfirmed")
                self.state, self.detail = "needs_attention", detail

    def stop(self) -> dict[str, Any]:
        with self.lock:
            if self.state == "stopping":
                return {"state": self.state, "detail": self.detail}
            self.cancel.set()
            self.stop_requested = True
            self.state, self.detail = "stopping", f"Requesting shutdown and checking {self.active_provider().capitalize()}."
            threading.Thread(target=self._stop, daemon=True).start()
            return {"state": self.state, "detail": self.detail}

    def _stop(self) -> None:
        worker = self.boot_thread
        if worker and worker.is_alive() and worker is not threading.current_thread():
            worker.join()
        provider = self.active_provider()
        try:
            result = self.manager.shutdown_provider(provider)
        except Exception:
            result = {"ok": False, "detail": "Stop unconfirmed. Check and cancel the session in the provider dashboard."}
        with self.lock:
            # A submission can be accepted while its status still describes the previous run.
            ambiguous = self._submitted and not self._run_seen and not result.get("observed_endpoint")
            if ambiguous:
                result = {"ok": False, "detail": "Stop unconfirmed after submission. Check the notebook in Kaggle."}
            active = self.store.active_session()
            if active:
                failure_status = "stop_ambiguous" if ambiguous else "stop_unconfirmed"
                self.store.update_session(active["id"], "stopped" if result.get("ok") else failure_status,
                                          ended=bool(result.get("ok")), confirmed=bool(result.get("ok")))
            self.state = "stopped" if result.get("ok") else "needs_attention"
            self.stop_requested = not result.get("ok")
            self.detail = result.get("detail", "Stop unconfirmed; check Kaggle.")
            self._submitted = self._run_seen = False
        self.refresh_quota()

    def confirm_stopped(self) -> None:
        """Record an explicit user confirmation after they check Kaggle themselves."""
        with self.lock:
            if not self.stop_requested or self.state == "stopping":
                raise SessionError("There is no unconfirmed stop to resolve.")
            active = self.store.active_session()
            if active:
                self.store.update_session(active["id"], "user_confirmed_stop", ended=True, confirmed=True)
            self.stop_requested = False
            target = "Modal container" if self.active_provider() == "modal" else "Kaggle notebook"
            self.state, self.detail = "stopped", f"You confirmed the {target} is stopped."

    def request_started(self) -> None:
        with self.lock:
            if self.state == "stopping":
                raise SessionError("The Kaggle session is stopping. Wait before sending another request.")
            self.active_requests += 1
            self.last_activity = time.monotonic()

    def request_finished(self) -> None:
        with self.lock:
            self.active_requests = max(0, self.active_requests - 1)
            self.last_activity = time.monotonic()

    def poll(self) -> None:
        """Reconcile remote state; reconnect without starting another notebook."""
        with self.lock:
            state = self.state
        if state in {"starting", "stopping"}:
            return
        active = self.store.active_session()
        with self.lock:
            if active and state in {"recovering", "needs_attention"}:
                if self._recovery_attempts >= 5 and not self.stop_requested:
                    return
                if time.monotonic() < self._next_recovery:
                    return
        provider = self.active_provider()
        if provider == "modal":
            with self.lock:
                # Probing inference can wake Modal; even a failed probe cannot confirm a stop.
                if self.stop_requested or self.state == "stopped":
                    return
        ep = self.manager.load_registry().get("providers", {}).get(provider, {})
        healthy = bool(ep and self.manager.check_health(ep, timeout=3.0))
        with self.lock:
            if self.state in {"starting", "stopping"} or (
                provider == "modal" and (self.stop_requested or self.state == "stopped")
            ):
                return
        if healthy:
            with self.lock:
                if self.state in {"starting", "stopping"} or (
                    provider == "modal" and (self.stop_requested or self.state == "stopped")
                ):
                    return
                if not active:
                    active = {"id": self.store.begin_session(ep.get("started_at"))}
                if not self.stop_requested:
                    self.store.update_session(active["id"], "ready")
                if self.stop_requested:
                    self.state, self.detail = "needs_attention", "The session is still reachable after Stop. Retry Stop or cancel it manually."
                elif self.state not in {"starting", "stopping"}:
                    self.state, self.detail = "ready", f"Connected to the {provider.capitalize()} model."
                    self._recovery_attempts, self._next_recovery = 0, 0.0
        elif active and provider == "modal":
            with self.lock:
                if self.stop_requested or self.state in {"starting", "stopping", "stopped"}:
                    return
                self.store.update_session(active["id"], "stopped", ended=True, confirmed=True)
                self.state, self.detail = "stopped", "Modal container scaled to zero."
                self.stop_requested = False
        elif active:
            with self.lock:
                if self.state in {"starting", "stopping"}:
                    return
                self.state, self.detail = "recovering", "Connection lost; checking Kaggle and looking for a new endpoint."
                self._recovery_attempts += 1
                self._next_recovery = time.monotonic() + min(60, 5 * (2 ** min(self._recovery_attempts - 1, 4)))
            self.manager.sync_from_kaggle()
            ep = self.manager.load_registry().get("providers", {}).get("kaggle", {})
            if ep and self.manager.check_health(ep, timeout=3.0):
                with self.lock:
                    if self.state != "recovering":
                        return
                    if self.stop_requested:
                        self.state, self.detail = "needs_attention", "The notebook is still reachable after Stop. Retry Stop or cancel it in Kaggle."
                    else:
                        self.state, self.detail = "ready", "Connection restored."
                        self._recovery_attempts, self._next_recovery = 0, 0.0
            else:
                remote = self.manager.kernel_status()["state"]
                with self.lock:
                    if self.state != "recovering":
                        return
                    if remote in TERMINAL:
                        if active["status"] == "stop_ambiguous":
                            self.state, self.detail = "needs_attention", "Kaggle may be showing the previous run. Check the notebook and confirm it is stopped."
                        else:
                            self.store.update_session(active["id"], "stopped", ended=True, confirmed=True)
                            self.state, self.detail = "stopped", f"Kaggle notebook is {remote.lower()}."
                            self.stop_requested = False
                    else:
                        if active["status"] == "stop_ambiguous" and remote in {"RUNNING", "QUEUED", "PENDING"}:
                            self.store.update_session(active["id"], "stop_unconfirmed")
                        self.state, self.detail = "needs_attention", "Endpoint unavailable; check notebook secrets or the Kaggle session, then retry."
        settings = self.store.settings()
        with self.lock:
            if self.state == "ready" and self.active_requests == 0:
                over_budget = settings["stop_at_budget"] and self.store.app_hours() >= settings["weekly_budget_hours"]
                if over_budget:
                    self.stop()
