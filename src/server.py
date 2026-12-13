"""Local Kaggle session API and web UI."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.manager import DEFAULT_PROVIDERS_PATH, ProviderError, ProviderManager
from src.session import SessionController, SessionError
from src.store import SessionStore, now_utc

WEB_DIR = Path(__file__).resolve().parent / "web"


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(..., min_length=1)
    max_tokens: int = Field(default=1024, ge=1, le=32768)
    temperature: float = Field(default=0.7, ge=0, le=2)
    stream: bool = False


class StartRequest(BaseModel):
    override_budget: bool = False


class SettingsRequest(BaseModel):
    provider: Literal["kaggle", "modal"] = "kaggle"
    weekly_budget_hours: float = Field(ge=0.1, le=168)
    warning_percent: int = Field(ge=1, le=100)
    block_at_budget: bool
    stop_at_budget: bool
    idle_seconds: int = Field(ge=0, le=86400)
    max_session_seconds: int = Field(ge=60, le=43200)


class EndpointRequest(BaseModel):
    provider: Literal["kaggle", "modal"] = "kaggle"
    base_url: str
    api_key: str
    model: str = "qwen3-14b-abliterated"
    started_at: str | None = None


def _loopback(host: str | None) -> bool:
    if host == "localhost":
        return True
    try:
        return bool(host and ipaddress.ip_address(host).is_loopback)
    except ValueError:
        return False


def create_app(manager: ProviderManager | None = None, *, store: SessionStore | None = None) -> FastAPI:
    mgr = manager or ProviderManager(DEFAULT_PROVIDERS_PATH)
    db = store or SessionStore(mgr.providers_path.parent / "sessions.sqlite3")
    controller = SessionController(mgr, db)

    async def monitor() -> None:
        quota_at = 0.0
        while True:
            try:
                await asyncio.to_thread(controller.poll)
                if time.monotonic() - quota_at >= 300:
                    controller.refresh_quota()
                    quota_at = time.monotonic()
            except Exception:
                # A temporary network or filesystem failure must not kill the watchdog.
                pass
            await asyncio.sleep(10)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        watcher = asyncio.create_task(monitor())
        try:
            yield
        finally:
            watcher.cancel()
            try:
                await watcher
            except asyncio.CancelledError:
                pass

    app = FastAPI(title="Cloud-Notebooks", version="0.2.0", lifespan=lifespan)
    app.state.controller = controller

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        host = urlsplit("http://" + request.headers.get("host", "")).hostname
        if not _loopback(host):
            return JSONResponse({"detail": "This service only accepts loopback hosts."}, status_code=403)
        origin = request.headers.get("origin")
        if origin:
            parsed = urlsplit(origin)
            expected = urlsplit(str(request.base_url))
            if (parsed.scheme, parsed.netloc) != (expected.scheme, expected.netloc):
                return JSONResponse({"detail": "Cross-origin requests are not allowed."}, status_code=403)
        return await call_next(request)

    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/session")
    def session() -> dict[str, Any]:
        return controller.snapshot()

    @app.post("/api/session/start")
    def start(body: StartRequest = StartRequest()) -> dict[str, Any]:
        try:
            return controller.start(body.override_budget)
        except SessionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/session/stop")
    def stop() -> dict[str, Any]:
        return controller.stop()

    @app.post("/api/session/confirm-stopped")
    def confirm_stopped() -> dict[str, bool]:
        try:
            controller.confirm_stopped()
            return {"ok": True}
        except SessionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/quota/refresh")
    def refresh_quota() -> dict[str, bool]:
        controller.refresh_quota()
        return {"ok": True}

    @app.post("/api/notebook/sync")
    def sync_notebook() -> dict[str, Any]:
        res = mgr.push_kaggle_kernel(db.settings(), execution_type="QuickSave")
        if not res.get("ok"):
            raise HTTPException(status_code=502, detail=res.get("detail", "Could not sync notebook to Kaggle."))
        return res

    @app.get("/api/dashboard")
    def dashboard() -> dict[str, Any]:
        return db.dashboard()

    @app.post("/api/settings")
    def settings(body: SettingsRequest) -> dict[str, Any]:
        return db.save_settings(body.model_dump())

    @app.post("/api/endpoint")
    def register_endpoint(body: EndpointRequest) -> dict[str, bool]:
        parsed = urlsplit(body.base_url)
        if parsed.scheme != "https" or not parsed.hostname or not parsed.path.rstrip("/").endswith("/v1"):
            raise HTTPException(status_code=400, detail="Enter an HTTPS endpoint ending in /v1.")
        mgr.register_endpoint({**body.model_dump(), "base_url": body.base_url.rstrip("/")}, provider_name=body.provider)
        return {"ok": True}

    @app.post("/chat")
    def chat(body: ChatRequest) -> Any:
        started = time.monotonic()
        started_at = now_utc().isoformat()
        messages = [m.model_dump() for m in body.messages]
        active_provider = str(db.settings().get("provider") or "kaggle").lower()
        try:
            _, ep = mgr.resolve_endpoint(provider=active_provider)
        except ProviderError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            controller.request_started()
        except SessionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if not body.stream:
            outcome = "error"
            try:
                used, reply = mgr.chat_completion(messages, provider=active_provider, max_tokens=body.max_tokens,
                                                  temperature=body.temperature)
                outcome = "success"
                return {"provider": used, "content": reply}
            except ProviderError as exc:
                raise HTTPException(status_code=502, detail=f"The {active_provider} inference server could not answer.") from exc
            finally:
                controller.request_finished()
                db.record_request(started_at, time.monotonic() - started, None, None, outcome)

        url = f"{ep['base_url'].rstrip('/')}/chat/completions"
        payload = {"model": ep["model"], "messages": messages, "max_tokens": body.max_tokens,
                   "temperature": body.temperature, "stream": True,
                   "stream_options": {"include_usage": True}}
        context = httpx.stream("POST", url, json=payload,
                               headers={"Authorization": f"Bearer {ep['api_key']}"}, timeout=180.0)
        try:
            response = context.__enter__()
            if response.status_code >= 400:
                status = response.status_code
                context.__exit__(None, None, None)
                raise ProviderError(f"Upstream returned HTTP {status}.")
        except Exception as exc:
            controller.request_finished()
            db.record_request(started_at, time.monotonic() - started, None, None, "error")
            raise HTTPException(status_code=502, detail="Could not connect to the Kaggle inference server.") from exc

        def events():
            first_token = None
            output_tokens = None
            outcome = "error"
            try:
                for line in response.iter_lines():
                    if not line:
                        continue
                    if line.startswith("data:"):
                        data = line[5:].strip()
                        if data == "[DONE]":
                            outcome = "success"
                        else:
                            try:
                                item = json.loads(data)
                                choices = item.get("choices") or []
                                delta = (choices[0].get("delta") or {}).get("content") if choices else None
                                if delta and first_token is None:
                                    first_token = time.monotonic() - started
                                usage = item.get("usage") or {}
                                tokens = usage.get("completion_tokens")
                                if isinstance(tokens, int) and tokens >= 0:
                                    output_tokens = tokens
                            except (ValueError, TypeError, AttributeError):
                                pass
                    yield f"{line}\n\n".encode("utf-8")
                if outcome != "success":
                    yield b'data: {"error":{"message":"Stream ended before completion."}}\n\n'
            except Exception:
                outcome = "error"
                yield b'data: {"error":{"message":"Connection to the model was interrupted."}}\n\n'
            finally:
                try:
                    context.__exit__(None, None, None)
                finally:
                    controller.request_finished()
                    db.record_request(started_at, time.monotonic() - started, first_token, output_tokens, outcome)

        return StreamingResponse(events(), media_type="text/event-stream")

    return app


app = create_app()


def main() -> None:
    import uvicorn

    host = os.environ.get("HOST", "127.0.0.1")
    if not _loopback(host):
        raise SystemExit("HOST must be a loopback address (127.0.0.1 or localhost).")
    uvicorn.run("src.server:app", host=host, port=int(os.environ.get("PORT", "8787")), reload=False)


if __name__ == "__main__":
    main()
