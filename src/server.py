"""FastAPI backend for provider management, exclusive switching, and chat streaming."""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import asdict
import asyncio
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.manager import DEFAULT_PROVIDERS_PATH, ProviderError, ProviderManager

WEB_DIR = Path(__file__).resolve().parent / "web"


class RegisterEndpointRequest(BaseModel):
    base_url: str
    api_key: str
    model: str = "qwen3-14b-abliterated"
    started_at: str | None = None
    set_active: bool = False
    set_default: bool = False


class SwitchRequest(BaseModel):
    provider: str
    strict: bool = True


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(..., min_length=1)
    provider: str | None = None
    max_tokens: int = 1024
    temperature: float = 0.7
    stream: bool = False
    fallback: bool = False


def create_app(
    manager: ProviderManager | None = None,
    auto_boot: bool | None = None,
    auto_shutdown_seconds: int | None = None,
) -> FastAPI:
    """Create the FastAPI app bound to a ProviderManager instance."""
    mgr = manager or ProviderManager(DEFAULT_PROVIDERS_PATH)
    do_auto_boot = (os.environ.get("AUTO_BOOT", "1") == "1") if auto_boot is None else auto_boot
    idle_timeout = (
        int(os.environ.get("AUTO_SHUTDOWN_SECONDS", "90"))
        if auto_shutdown_seconds is None
        else auto_shutdown_seconds
    )
    shutdown_on_exit = os.environ.get("SHUTDOWN_ON_EXIT", "1") == "1"

    hb_state: dict[str, Any] = {"seen": False, "last_ts": 0.0}

    async def _heartbeat_watcher() -> None:
        while True:
            await asyncio.sleep(10)
            if idle_timeout <= 0 or not hb_state["seen"]:
                continue
            if time.monotonic() - hb_state["last_ts"] >= idle_timeout:
                hb_state["seen"] = False
                reg = mgr.load_registry()
                active = reg.get("active", reg.get("default", "kaggle"))
                ep = reg.get("providers", {}).get(active)
                if ep and await asyncio.to_thread(mgr.check_health, ep, 3.0):
                    await asyncio.to_thread(mgr.shutdown_provider, active)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if do_auto_boot and mgr.has_kaggle_creds():
            threading.Thread(target=mgr.boot_kaggle, daemon=True).start()
        watcher = asyncio.create_task(_heartbeat_watcher())
        try:
            yield
        finally:
            watcher.cancel()
            if shutdown_on_exit:
                reg = mgr.load_registry()
                active = reg.get("active", reg.get("default", "kaggle"))
                ep = reg.get("providers", {}).get(active)
                if ep and mgr.check_health(ep, timeout=2.0):
                    mgr.shutdown_provider(active)

    app = FastAPI(title="Cloud-Notebooks Provider API", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/heartbeat")
    def heartbeat() -> dict[str, Any]:
        hb_state["seen"] = True
        hb_state["last_ts"] = time.monotonic()
        return {"ok": True, "auto_shutdown_seconds": idle_timeout}

    @app.post("/boot/{name}")
    def boot_provider(name: str) -> dict[str, Any]:
        target = name.lower()
        if target != "kaggle":
            raise HTTPException(
                status_code=400,
                detail="Only 'kaggle' supports headless auto-boot. Open your Colab tab to start Colab.",
            )
        if not mgr.has_kaggle_creds():
            raise HTTPException(
                status_code=400,
                detail="Local Kaggle credentials missing (~/.kaggle/kaggle.json or KAGGLE_USERNAME/KAGGLE_KEY).",
            )
        if mgr.booting_provider == "kaggle":
            return {"ok": True, "booting": "kaggle"}
        threading.Thread(target=mgr.boot_kaggle, daemon=True).start()
        return {"ok": True, "booting": "kaggle"}

    @app.get("/status")
    def status() -> dict[str, Any]:
        return mgr.status()

    @app.post("/providers/{name}/register")
    def register_provider(name: str, body: RegisterEndpointRequest) -> dict[str, Any]:
        endpoint = {
            "provider": name.lower(),
            "base_url": body.base_url.rstrip("/"),
            "api_key": body.api_key,
            "model": body.model,
        }
        if body.started_at:
            endpoint["started_at"] = body.started_at
        reg = mgr.register_endpoint(
            endpoint,
            provider_name=name,
            set_active=body.set_active,
            set_default=body.set_default,
        )
        return {
            "ok": True,
            "default": reg["default"],
            "active": reg["active"],
            "providers": sorted(reg["providers"]),
        }

    @app.post("/sync")
    def sync_providers() -> dict[str, Any]:
        return mgr.sync_from_kaggle()

    @app.post("/switch")
    def switch_provider(body: SwitchRequest) -> dict[str, Any]:
        try:
            result = mgr.switch_provider(body.provider, strict_exclusive=body.strict)
        except ProviderError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return asdict(result)

    @app.post("/shutdown/{name}")
    def shutdown_provider(name: str) -> dict[str, Any]:
        try:
            return mgr.shutdown_provider(name.lower())
        except ProviderError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/chat")
    def chat(body: ChatRequest) -> Any:
        msgs = [m.model_dump() for m in body.messages]
        if body.stream:
            try:
                chosen, _ = mgr.resolve_endpoint(provider=body.provider)
            except ProviderError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            return StreamingResponse(
                mgr.stream_chat_completion(
                    msgs,
                    provider=chosen,
                    max_tokens=body.max_tokens,
                    temperature=body.temperature,
                ),
                media_type="text/event-stream",
            )

        try:
            used, reply = mgr.chat_completion(
                msgs,
                provider=body.provider,
                max_tokens=body.max_tokens,
                temperature=body.temperature,
                fallback=body.fallback,
            )
        except ProviderError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return {"provider": used, "content": reply}

    return app


app = create_app()

def main() -> None:
    """Run the local provider API and web UI server."""
    import uvicorn

    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8787"))
    uvicorn.run("src.server:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
