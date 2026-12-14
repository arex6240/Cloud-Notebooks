"""Kaggle notebook management and OpenAI-compatible inference."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Iterator

import httpx

_PROJECT_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = (Path(os.environ["CLOUD_NOTEBOOKS_HOME"]).expanduser() if os.environ.get("CLOUD_NOTEBOOKS_HOME") else
            _PROJECT_DIR if (_PROJECT_DIR / "pyproject.toml").exists() else
            Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local" / "share")) / "Cloud-Notebooks")
KAGGLE_NOTEBOOK_DIR = Path(__file__).resolve().parent / "resources"
DEFAULT_PROVIDERS_PATH = ROOT_DIR / ".local" / "providers.json"
LEGACY_ENDPOINT_PATH = ROOT_DIR / ".local" / "endpoint.json"
DEFAULT_PROVIDER = "kaggle"
SUPPORTED_PROVIDERS = ("kaggle", "modal")


def _load_dotenv(env_path: Path, override: bool = False) -> dict[str, str]:
    """Load key/value pairs from a .env file into os.environ and return them."""
    loaded: dict[str, str] = {}
    if not env_path.exists():
        return loaded
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            loaded[key] = val
            if override:
                os.environ[key] = val
            else:
                os.environ.setdefault(key, val)
    return loaded


_load_dotenv(ROOT_DIR / ".env")


def _load_kernel_metadata(notebook_dir: Path = KAGGLE_NOTEBOOK_DIR) -> dict[str, Any]:
    """Load kernel metadata from kernel-metadata.json, falling back to template."""
    meta_path = (ROOT_DIR / ".local" / "kernel-metadata.json" if notebook_dir == KAGGLE_NOTEBOOK_DIR
                 else notebook_dir / "kernel-metadata.json")
    if not meta_path.exists():
        meta_path = notebook_dir / "kernel-metadata.template.json"
    return json.loads(meta_path.read_text(encoding="utf-8"))


def _kaggle_username() -> str:
    """Resolve Kaggle username from KAGGLE_USERNAME env var or ~/.kaggle/kaggle.json."""
    ku = os.environ.get("KAGGLE_USERNAME", "").strip()
    if ku:
        return ku
    for p in (Path.home() / ".kaggle" / "kaggle.json", Path.home() / ".config" / "kaggle" / "kaggle.json"):
        if p.exists():
            try:
                u = json.loads(p.read_text(encoding="utf-8")).get("username", "").strip()
                if u:
                    return u
            except Exception:
                pass
    return ""


def _kaggle_kernel_ref() -> str:
    """Resolve `<username>/<kernel_slug>` from env vars."""
    explicit = os.environ.get("KAGGLE_KERNEL_REF", "").strip()
    if explicit and "/" in explicit:
        return explicit
    user = _kaggle_username()
    slug = os.environ.get("KAGGLE_KERNEL_SLUG", "qwen3-14b-abliterated-server").strip()
    return f"{user}/{slug}" if user else slug


def _kaggle_endpoint_datasets() -> dict[str, str]:
    """Resolve the Kaggle endpoint dataset slug."""
    user = _kaggle_username()
    kaggle_ds = os.environ.get("KAGGLE_ENDPOINT_DATASET", "cloud-llm-endpoint").strip()
    if user and "/" not in kaggle_ds:
        kaggle_ds = f"{user}/{kaggle_ds}"
    return {"kaggle": kaggle_ds}


class ProviderError(RuntimeError):
    """Raised on provider configuration, exclusivity, or upstream failures."""


class ProviderManager:
    """Manages the Kaggle endpoint and inference calls."""

    def __init__(self, providers_path: Path = DEFAULT_PROVIDERS_PATH) -> None:
        self.providers_path = providers_path
        self.booting_provider: str | None = None
        self.boot_error: str | None = None
        self._registry_lock = threading.RLock()

    @staticmethod
    def _kaggle_auth() -> tuple[dict[str, str], tuple[str, str] | None]:
        """Return (headers, basic_auth) for Kaggle REST API from access_token or kaggle.json."""
        tok = os.environ.get("KAGGLE_API_TOKEN", "").strip()
        if not tok:
            for p in (Path.home() / ".kaggle" / "access_token", Path.home() / ".config" / "kaggle" / "access_token"):
                if p.exists():
                    try:
                        tok = p.read_text(encoding="utf-8").strip()
                    except OSError:
                        continue
                    if tok:
                        break
        if tok:
            return {"Authorization": f"Bearer {tok}"}, None

        ku, kk = os.environ.get("KAGGLE_USERNAME", "").strip(), os.environ.get("KAGGLE_KEY", "").strip()
        if ku and kk:
            return {}, (ku, kk)
        for p in (Path.home() / ".kaggle" / "kaggle.json", Path.home() / ".config" / "kaggle" / "kaggle.json"):
            if p.exists():
                try:
                    d = json.loads(p.read_text(encoding="utf-8"))
                    if d.get("username") and d.get("key"):
                        return {}, (d["username"], d["key"])
                except (OSError, ValueError, AttributeError):
                    continue
        return {}, None

    @staticmethod
    def has_kaggle_creds() -> bool:
        """Return True if local Kaggle credentials are configured."""
        headers, basic = ProviderManager._kaggle_auth()
        return bool(headers or basic)

    def load_registry(self, config_path: Path | None = None) -> dict[str, Any]:
        """Load provider registry from disk, legacy endpoint.json, or env vars."""
        if config_path:
            data = json.loads(config_path.read_text(encoding="utf-8"))
            name = DEFAULT_PROVIDER
            return {"default": name, "active": name, "providers": {name: data}}

        if self.providers_path.exists():
            reg = json.loads(self.providers_path.read_text(encoding="utf-8"))
            # Keep legacy entries on disk, but never select a retired provider.
            reg["default"] = reg.get("default") if reg.get("default") in SUPPORTED_PROVIDERS else DEFAULT_PROVIDER
            reg["active"] = reg.get("active") if reg.get("active") in SUPPORTED_PROVIDERS else DEFAULT_PROVIDER
            reg.setdefault("providers", {})
            return reg

        if LEGACY_ENDPOINT_PATH.exists():
            data = json.loads(LEGACY_ENDPOINT_PATH.read_text(encoding="utf-8"))
            name = DEFAULT_PROVIDER
            return {"default": DEFAULT_PROVIDER, "active": name, "providers": {name: data}}

        base_url = os.environ.get("LLM_BASE_URL", "").rstrip("/")
        api_key = os.environ.get("LLM_API_KEY", "")
        model = os.environ.get("LLM_MODEL", "qwen3-14b-abliterated")
        if base_url and api_key:
            return {
                "default": DEFAULT_PROVIDER,
                "active": DEFAULT_PROVIDER,
                "providers": {DEFAULT_PROVIDER: {"base_url": base_url, "api_key": api_key, "model": model}},
            }

        return {"default": DEFAULT_PROVIDER, "active": DEFAULT_PROVIDER, "providers": {}}

    def save_registry(self, registry: dict[str, Any]) -> None:
        """Persist provider registry to disk."""
        self.providers_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self.providers_path.with_suffix(".tmp")
        temp_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")
        temp_path.replace(self.providers_path)

    def register_endpoint(
        self,
        endpoint: dict[str, Any],
        provider_name: str | None = None,
        set_active: bool = False,
        set_default: bool = False,
    ) -> dict[str, Any]:
        """Insert or update a supported provider endpoint."""
        name = str(provider_name or endpoint.get("provider") or DEFAULT_PROVIDER).lower()
        if name not in SUPPORTED_PROVIDERS:
            raise ProviderError("Supported providers: kaggle, modal.")
        with self._registry_lock:
            reg = self.load_registry()
            reg.setdefault("providers", {})[name] = endpoint
            if set_active:
                reg["active"] = name
            if set_default:
                reg["default"] = name
            if reg.get("default") not in SUPPORTED_PROVIDERS:
                reg["default"] = DEFAULT_PROVIDER
            if reg.get("active") not in SUPPORTED_PROVIDERS:
                reg["active"] = DEFAULT_PROVIDER
            self.save_registry(reg)
            return reg

    def register_endpoint_file(
        self,
        endpoint_file: Path,
        provider_name: str | None = None,
        set_active: bool = False,
        set_default: bool = False,
    ) -> dict[str, Any]:
        """Load an endpoint.json file and register it in providers.json."""
        endpoint = json.loads(endpoint_file.read_text(encoding="utf-8"))
        return self.register_endpoint(
            endpoint,
            provider_name=provider_name,
            set_active=set_active,
            set_default=set_default,
        )

    def check_health(self, endpoint: dict[str, Any], timeout: float = 5.0) -> bool:
        """Return True if the provider's OpenAI /models endpoint returns 200 OK."""
        base_url = endpoint.get("base_url", "").rstrip("/")
        if not base_url:
            return False
        url = f"{base_url}/models"
        headers = {"Authorization": f"Bearer {endpoint.get('api_key', '')}"}
        try:
            resp = httpx.get(url, headers=headers, timeout=timeout)
            return resp.status_code == 200
        except Exception:
            return False

    def status(self, timeout: float = 5.0) -> dict[str, Any]:
        """Return online/offline status for all registered providers."""
        reg = self.load_registry()
        providers_status: dict[str, dict[str, Any]] = {}
        for name, ep in reg.get("providers", {}).items():
            if name not in SUPPORTED_PROVIDERS:
                continue
            providers_status[name] = {
                "online": self.check_health(ep, timeout=timeout),
                "base_url": ep.get("base_url", ""),
                "model": ep.get("model", ""),
                "started_at": ep.get("started_at"),
            }
        return {
            "default": reg.get("default", DEFAULT_PROVIDER),
            "active": reg.get("active", reg.get("default", DEFAULT_PROVIDER)),
            "booting": self.booting_provider,
            "boot_error": self.boot_error,
            "kaggle_creds": self.has_kaggle_creds(),
            "providers": providers_status,
        }

    def push_kaggle_kernel(self, settings: dict[str, Any] | None = None, *, execution_type: str = "SaveAndRunAll") -> dict[str, Any]:
        """Push the Kaggle inference notebook via Kaggle REST API without waiting for boot."""
        if not self.has_kaggle_creds():
            return {
                "ok": False,
                "detail": "Local Kaggle credentials missing (~/.kaggle/kaggle.json or KAGGLE_USERNAME/KAGGLE_KEY).",
            }
        kernel_ref = _kaggle_kernel_ref()
        if "/" not in kernel_ref:
            return {
                "ok": False,
                "detail": "KAGGLE_USERNAME is not configured (set it in .env or ~/.kaggle/kaggle.json).",
            }
        headers, basic = self._kaggle_auth()
        meta = _load_kernel_metadata()
        notebook = json.loads((KAGGLE_NOTEBOOK_DIR / meta["code_file"]).read_text(encoding="utf-8"))
        config = settings or {}
        # Embed only non-secret runtime settings. Kaggle credentials stay in Kaggle Secrets.
        runtime = {
            "CLOUD_IDLE_TIMEOUT_SECONDS": str(int(config.get("idle_seconds", 900))),
            "CLOUD_MAX_SESSION_SECONDS": str(int(config.get("max_session_seconds", 7200))),
            "KAGGLE_ENDPOINT_DATASET": _kaggle_endpoint_datasets()["kaggle"].split("/", 1)[-1],
            "KAGGLE_MODEL_SLUG": os.environ.get("KAGGLE_MODEL_SLUG", "qwen3-14b-abliterated-gguf"),
        }
        notebook["cells"].insert(0, {"cell_type": "code", "execution_count": None, "metadata": {},
                                     "outputs": [], "source": [
                                         "import os, time, threading\n", f"os.environ.update({runtime!r})\n",
                                         "_cloud_boot_start = time.monotonic()\n",
                                         "def _cloud_expire():\n    print('Maximum session duration reached.', flush=True)\n    os._exit(1)\n",
                                         "_cloud_watchdog = threading.Timer(int(os.environ['CLOUD_MAX_SESSION_SECONDS']), _cloud_expire)\n",
                                         "_cloud_watchdog.daemon = True\n", "_cloud_watchdog.start()\n"]})
        nb_text = json.dumps(notebook)
        payload = {
            "slug": kernel_ref,
            "newTitle": meta["title"],
            "text": nb_text,
            "language": meta["language"],
            "kernelType": meta["kernel_type"],
            "isPrivate": meta["is_private"],
            "enableGpu": meta["enable_gpu"],
            "enableInternet": meta["enable_internet"],
            "machineShape": meta.get("machine_shape", "NvidiaTeslaT4"),
            "kernelExecutionType": execution_type,
        }
        resp = httpx.post(
            "https://www.kaggle.com/api/v1/kernels/push",
            json=payload,
            headers=headers,
            auth=basic,
            timeout=60.0,
        )
        if resp.status_code >= 400:
            return {"ok": False, "detail": f"Kaggle notebook submission returned HTTP {resp.status_code}."}
        try:
            result = resp.json()
        except ValueError:
            return {"ok": False, "uncertain": True, "detail": "Kaggle returned an unreadable submission response. Check the notebook before retrying."}
        if not isinstance(result, dict):
            return {"ok": False, "uncertain": True, "detail": "Kaggle returned an unexpected submission response. Check the notebook before retrying."}
        if result.get("error"):
            return {"ok": False, "detail": "Kaggle rejected the notebook submission. Check the notebook settings and credentials."}
        return {
            "ok": True,
            "kernel_ref": kernel_ref,
            "url": f"https://www.kaggle.com/code/{kernel_ref}",
        }

    def kernel_status(self) -> dict[str, str]:
        """Return a confirmed Kaggle state, not an inference from tunnel health."""
        ref = _kaggle_kernel_ref()
        headers, basic = self._kaggle_auth()
        if "/" not in ref or not (headers or basic):
            return {"state": "UNKNOWN", "detail": "Kaggle credentials or username are missing."}
        user, slug = ref.split("/", 1)
        try:
            response = httpx.get("https://www.kaggle.com/api/v1/kernels/status",
                                 params={"userName": user, "kernelSlug": slug},
                                 headers=headers, auth=basic, timeout=15.0)
            if response.status_code == 404:
                return {"state": "NOT_FOUND"}
            if response.status_code != 200:
                return {"state": "UNKNOWN", "detail": f"Kaggle status returned HTTP {response.status_code}."}
            raw = str(response.json().get("status", "")).split(".")[-1]
            normalized = re.sub(r"[^a-z0-9]", "", raw.lower())
            state = {
                "cancelacknowledged": "CANCEL_ACKNOWLEDGED", "cancelrequested": "CANCEL_REQUESTED",
                "newscript": "NEW_SCRIPT",
            }.get(normalized, raw.upper())
            return {"state": state or "UNKNOWN"}
        except (httpx.HTTPError, ValueError):
            return {"state": "UNKNOWN", "detail": "Could not contact Kaggle to check the notebook."}

    def boot_kaggle(self, timeout_seconds: int = 600, *, settings: dict[str, Any] | None = None,
                    on_stage=None, cancelled=None) -> dict[str, Any]:
        """Push/run Kaggle server notebook and wait until its new endpoint is online."""
        if not self.has_kaggle_creds():
            msg = "Local Kaggle credentials missing (~/.kaggle/kaggle.json or KAGGLE_USERNAME/KAGGLE_KEY)."
            self.boot_error = msg
            return {"ok": False, "detail": msg}

        reg = self.load_registry()
        kaggle_ep = reg.get("providers", {}).get("kaggle", {})
        if kaggle_ep and self.check_health(kaggle_ep, timeout=3.0):
            self.boot_error = None
            return {"ok": True, "already_online": True}
        if not kaggle_ep:
            # A previous local install may have no cached endpoint even though the
            # notebook is still running. Look for it before submitting another run.
            self.sync_from_kaggle()
            kaggle_ep = self.load_registry().get("providers", {}).get("kaggle", {})
            if kaggle_ep and self.check_health(kaggle_ep, timeout=3.0):
                return {"ok": True, "already_online": True}

        self.booting_provider = "kaggle"
        self.boot_error = None
        previous_started_at = kaggle_ep.get("started_at")
        try:
            state = self.kernel_status()
            remote = state["state"]
            if remote == "UNKNOWN":
                return {"ok": False, "detail": state.get("detail", "Kaggle status is unknown; retry when connected."), "uncertain": True}
            running = remote in {"RUNNING", "QUEUED", "PENDING", "NEW", "WAITING", "CANCEL_REQUESTED"}
            if not running and remote not in {"NOT_FOUND", "NEW_SCRIPT", "COMPLETE", "COMPLETED", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED"}:
                return {"ok": False, "detail": f"Kaggle reported {remote}; check the notebook before retrying.", "uncertain": True}
            if not running:
                if cancelled and cancelled():
                    return {"ok": False, "detail": "Start cancelled."}
                if on_stage:
                    on_stage("Submitting notebook to Kaggle")
                push_res = self.push_kaggle_kernel(settings)
                if not push_res.get("ok"):
                    return {"ok": False, "detail": push_res["detail"], "uncertain": push_res.get("uncertain", False)}
            if on_stage:
                on_stage("Waiting for the Kaggle endpoint")

            deadline = time.monotonic() + timeout_seconds
            endpoint_datasets = _kaggle_endpoint_datasets()
            run_reported = False
            queue_reported = False
            k_status = "UNKNOWN"
            observed_new_run = running
            while time.monotonic() < deadline:
                if cancelled and cancelled():
                    return {"ok": False, "detail": "Start cancelled; checking whether the remote session stopped.", "uncertain": True}
                k_status = self.kernel_status()["state"]
                if k_status in {"QUEUED", "RUNNING", "PENDING"}:
                    observed_new_run = True
                if k_status == "QUEUED" and on_stage and not queue_reported:
                    on_stage("Queued for a Kaggle GPU")
                    queue_reported = True
                if k_status == "RUNNING" and on_stage and not run_reported:
                    on_stage("Kaggle notebook is running; waiting for the endpoint")
                    run_reported = True
                if k_status in ("ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED") and (observed_new_run or k_status != remote):
                    return {"ok": False, "detail": f"Kaggle notebook exited with status: {k_status}."}
                if k_status in {"COMPLETE", "COMPLETED"} and observed_new_run:
                    return {"ok": False, "detail": "Kaggle finished before publishing an endpoint. Check the notebook logs."}
                sync_res = self.sync_from_kaggle({"kaggle": endpoint_datasets["kaggle"]})
                if sync_res.get("kaggle", {}).get("ok"):
                    new_ep = self.load_registry().get("providers", {}).get("kaggle", {})
                    if (running or new_ep.get("started_at") != previous_started_at) and self.check_health(new_ep, timeout=3.0):
                        return {"ok": True, "already_online": False, "base_url": new_ep.get("base_url")}
                if cancelled and cancelled():
                    break
                time.sleep(5)

            if k_status == "QUEUED":
                return {"ok": False, "detail": "Kaggle is still waiting for a GPU. Check the notebook or cancel the queued session in Kaggle.", "uncertain": True}
            return {"ok": False, "detail": "Endpoint not ready. Check notebook secrets and Kaggle logs before retrying.", "uncertain": True}
        except Exception:
            return {"ok": False, "detail": "Could not start or connect to Kaggle. Check the notebook and network.", "uncertain": True}
        finally:
            self.booting_provider = None

    def sync_from_kaggle(
        self, datasets: dict[str, str] | None = None
    ) -> dict[str, dict[str, Any]]:
        """Download latest endpoint.json from Kaggle Datasets if local Kaggle auth exists."""
        headers, basic = self._kaggle_auth()
        if not (headers or basic):
            return {
                "error": {
                    "ok": False,
                    "detail": (
                        "Local Kaggle credentials not found (~/.kaggle/access_token or "
                        "~/.kaggle/kaggle.json). Register endpoints via /providers/{name}/register."
                    ),
                }
            }

        results: dict[str, dict[str, Any]] = {}
        for name, slug in (datasets or _kaggle_endpoint_datasets()).items():
            try:
                url = f"https://www.kaggle.com/api/v1/datasets/download/{slug}/endpoint.json"
                resp = httpx.get(url, headers=headers, auth=basic, follow_redirects=True, timeout=30.0)
                if resp.status_code >= 400:
                    results[name] = {"ok": False, "detail": f"Endpoint download returned HTTP {resp.status_code}."}
                    continue
                endpoint = resp.json()
                self.register_endpoint(endpoint, provider_name=name)
                results[name] = {"ok": True, "dataset": slug}
            except Exception:
                results[name] = {"ok": False, "detail": "Could not download or validate the endpoint."}
        return results

    def boot_modal(self, timeout_seconds: int = 300, *, on_stage=None, cancelled=None) -> dict[str, Any]:
        """Warm up a deployed Modal endpoint (cold start happens on /models request)."""
        modal_ep = self.load_registry().get("providers", {}).get("modal", {})
        if not (modal_ep.get("base_url") and modal_ep.get("api_key")):
            return {"ok": False, "detail": "Modal endpoint URL and API key are missing. Configure them in Session settings."}
        self.booting_provider = "modal"
        self.boot_error = None
        try:
            if on_stage:
                on_stage("Waking up the Modal GPU container")
            deadline = time.monotonic() + timeout_seconds
            while time.monotonic() < deadline:
                if cancelled and cancelled():
                    return {"ok": False, "detail": "Start cancelled."}
                remaining = max(5.0, deadline - time.monotonic())
                if self.check_health(modal_ep, timeout=min(120.0, remaining)):
                    return {"ok": True, "already_online": False, "base_url": modal_ep.get("base_url")}
                if cancelled and cancelled():
                    break
                time.sleep(5)
            return {"ok": False, "detail": "Modal endpoint did not become ready in time. Check `modal app logs`.", "uncertain": True}
        except Exception:
            return {"ok": False, "detail": "Could not reach the Modal endpoint.", "uncertain": True}
        finally:
            self.booting_provider = None

    def shutdown_provider(self, name: str = "kaggle", timeout: float = 20.0) -> dict[str, Any]:
        """Request shutdown and require confirmation before reporting success."""
        if name == "modal":
            cli_result = _stop_modal_containers("cloud-notebooks-llm")
            if cli_result is not None:
                stopped_ids, failed_count = cli_result
                if failed_count:
                    return {
                        "ok": False,
                        "detail": "Modal stop unconfirmed. Retry Stop or verify active containers in Modal.",
                        "observed_endpoint": False,
                    }
                if stopped_ids:
                    return {
                        "ok": True,
                        "detail": f"Stopped Modal container(s): {', '.join(stopped_ids)}.",
                        "observed_endpoint": True,
                    }
                return {"ok": True, "detail": "No active Modal containers were running.", "observed_endpoint": False}
            ep = self.load_registry().get("providers", {}).get("modal", {})
            base_url = ep.get("base_url", "").rstrip("/")
            if base_url:
                origin = base_url[:-3] if base_url.endswith("/v1") else base_url
                try:
                    resp = httpx.post(
                        f"{origin}/admin/shutdown",
                        headers={"Authorization": f"Bearer {ep.get('api_key', '')}"},
                        timeout=10.0,
                    )
                    if 200 <= resp.status_code < 300:
                        return {
                            "ok": False,
                            "detail": "Modal shutdown requested but unconfirmed. Verify active containers in Modal.",
                            "observed_endpoint": True,
                        }
                except httpx.HTTPError:
                    pass
            return {
                "ok": False,
                "detail": "Modal stop unconfirmed. Verify active containers in Modal.",
                "observed_endpoint": False,
            }
        if name != DEFAULT_PROVIDER:
            raise ProviderError("Supported providers: kaggle, modal.")
        reg = self.load_registry()
        providers = reg.get("providers", {})
        ep = providers.get(name, {})
        observed_endpoint = bool(ep and self.check_health(ep, timeout=3.0))
        if ep.get("base_url"):
            base_url = ep["base_url"].rstrip("/")
            origin = base_url[:-3] if base_url.endswith("/v1") else base_url
            try:
                httpx.post(f"{origin}/admin/shutdown", headers={"Authorization": f"Bearer {ep.get('api_key', '')}"}, timeout=5.0)
            except httpx.HTTPError:
                pass
        deadline = time.monotonic() + timeout
        while True:
            state = self.kernel_status()["state"]
            if state in {"COMPLETE", "COMPLETED", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED", "NOT_FOUND", "NEW_SCRIPT"} and not (ep and self.check_health(ep, timeout=2.0)):
                return {"ok": True, "detail": f"Kaggle confirmed the notebook is {state.lower()}.",
                        "observed_endpoint": observed_endpoint}
            if time.monotonic() >= deadline or state == "UNKNOWN":
                return {"ok": False, "detail": "Stop unconfirmed. Check and cancel the notebook in Kaggle."}
            time.sleep(2)

    def resolve_endpoint(
        self, provider: str | None = None, config_path: Path | None = None
    ) -> tuple[str, dict[str, Any]]:
        """Resolve (provider_name, endpoint_dict) using explicit provider or session active."""
        reg = self.load_registry(config_path=config_path)
        providers = reg.get("providers", {})
        if not providers:
            raise ProviderError("No providers configured. Register an endpoint first.")
        chosen = (provider or reg.get("active") or reg.get("default") or DEFAULT_PROVIDER).lower()
        if chosen not in SUPPORTED_PROVIDERS:
            raise ProviderError("Supported providers: kaggle, modal.")
        if chosen not in providers:
            available = ", ".join(sorted(providers))
            raise ProviderError(f"Unknown provider '{chosen}'. Available: {available}")
        return chosen, providers[chosen]

    def chat_completion(
        self,
        messages: list[dict[str, str]],
        provider: str | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        config_path: Path | None = None,
    ) -> tuple[str, str]:
        """Send a non-streaming chat completion request."""
        reg = self.load_registry(config_path=config_path)
        chosen, _ = self.resolve_endpoint(provider=provider, config_path=config_path)
        order = [chosen]

        last_err: Exception | None = None
        for name in order:
            ep = reg["providers"][name]
            try:
                content = _post_chat_sync(ep, messages, max_tokens, temperature)
                return name, content
            except Exception as exc:
                last_err = exc
        raise ProviderError(f"All providers failed. Last error: {last_err}")

    def stream_chat_completion(
        self,
        messages: list[dict[str, str]],
        provider: str | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.7,
    ) -> Iterator[bytes]:
        """Yield raw SSE chunks from the selected provider's /chat/completions endpoint."""
        _, ep = self.resolve_endpoint(provider=provider)
        url = f"{ep['base_url'].rstrip('/')}/chat/completions"
        payload = {
            "model": ep["model"],
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {ep['api_key']}",
        }
        with httpx.stream("POST", url, json=payload, headers=headers, timeout=180.0) as resp:
            if resp.status_code >= 400:
                body = resp.read().decode("utf-8", errors="replace")
                raise ProviderError(f"HTTP {resp.status_code} from {url}: {body}")
            for line in resp.iter_lines():
                if line:
                    yield f"{line}\n\n".encode("utf-8")


def _stop_modal_containers(app_name: str) -> tuple[list[str], int] | None:
    """Return successfully stopped IDs and a failure count, or None if listing failed."""
    modal_bin = shutil.which("modal")
    if not modal_bin:
        return None
    try:
        res = subprocess.run([modal_bin, "container", "list", "--json"], capture_output=True, text=True, timeout=15)
        if res.returncode != 0:
            return None
        containers = json.loads(res.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    if not isinstance(containers, list) or any(
        not isinstance(item, dict) or not isinstance(item.get("app_name"), str) for item in containers
    ):
        return None
    stopped: list[str] = []
    failed_count = 0
    for item in containers:
        if item.get("app_name") != app_name:
            continue
        cid = item.get("container_id")
        if not isinstance(cid, str) or not cid:
            failed_count += 1
            continue
        try:
            stop_res = subprocess.run(
                [modal_bin, "container", "stop", "-y", cid], capture_output=True, text=True, timeout=20
            )
        except (OSError, subprocess.SubprocessError):
            failed_count += 1
            continue
        if stop_res.returncode == 0:
            stopped.append(cid)
        else:
            failed_count += 1
    return stopped, failed_count


def _post_chat_sync(
    endpoint: dict[str, Any],
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
) -> str:
    url = f"{endpoint['base_url'].rstrip('/')}/chat/completions"
    payload = {
        "model": endpoint["model"],
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {endpoint['api_key']}",
    }
    resp = httpx.post(url, json=payload, headers=headers, timeout=180.0)
    if resp.status_code >= 400:
        raise ProviderError(f"HTTP {resp.status_code} from {url}: {resp.text}")
    data = resp.json()
    return data["choices"][0]["message"]["content"]
