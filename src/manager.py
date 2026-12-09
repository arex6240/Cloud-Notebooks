"""Provider management and OpenAI-compatible routing for Kaggle and Colab."""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import httpx

ROOT_DIR = Path(__file__).resolve().parent.parent
KAGGLE_NOTEBOOK_DIR = ROOT_DIR / "kaggle"
DEFAULT_PROVIDERS_PATH = ROOT_DIR / ".local" / "providers.json"
LEGACY_ENDPOINT_PATH = ROOT_DIR / ".local" / "endpoint.json"
DEFAULT_PROVIDER = "kaggle"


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
    meta_path = notebook_dir / "kernel-metadata.json"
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
    """Resolve Kaggle/Colab endpoint dataset slugs from env vars."""
    user = _kaggle_username()
    kaggle_ds = os.environ.get("KAGGLE_ENDPOINT_DATASET", "cloud-llm-endpoint").strip()
    colab_ds = os.environ.get("KAGGLE_COLAB_ENDPOINT_DATASET", "cloud-llm-endpoint-colab").strip()
    if user and "/" not in kaggle_ds:
        kaggle_ds = f"{user}/{kaggle_ds}"
    if user and "/" not in colab_ds:
        colab_ds = f"{user}/{colab_ds}"
    return {"kaggle": kaggle_ds, "colab": colab_ds}


@dataclass
class SwitchResult:
    """Outcome of a provider switch attempt."""

    active: str
    default: str
    shutdown: dict[str, dict[str, Any]]


class ProviderError(RuntimeError):
    """Raised on provider configuration, exclusivity, or upstream failures."""


class ProviderManager:
    """Manages Kaggle/Colab endpoints, exclusivity checks, and inference calls."""

    def __init__(self, providers_path: Path = DEFAULT_PROVIDERS_PATH) -> None:
        self.providers_path = providers_path
        self.booting_provider: str | None = None
        self.boot_error: str | None = None

    @staticmethod
    def _kaggle_auth() -> tuple[dict[str, str], tuple[str, str] | None]:
        """Return (headers, basic_auth) for Kaggle REST API from access_token or kaggle.json."""
        tok = os.environ.get("KAGGLE_API_TOKEN", "").strip()
        if not tok:
            for p in (Path.home() / ".kaggle" / "access_token", Path.home() / ".config" / "kaggle" / "access_token"):
                if p.exists():
                    tok = p.read_text(encoding="utf-8").strip()
                    break
        if tok:
            return {"Authorization": f"Bearer {tok}"}, None

        ku, kk = os.environ.get("KAGGLE_USERNAME", "").strip(), os.environ.get("KAGGLE_KEY", "").strip()
        if ku and kk:
            return {}, (ku, kk)
        for p in (Path.home() / ".kaggle" / "kaggle.json", Path.home() / ".config" / "kaggle" / "kaggle.json"):
            if p.exists():
                d = json.loads(p.read_text(encoding="utf-8"))
                if d.get("username") and d.get("key"):
                    return {}, (d["username"], d["key"])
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
            name = str(data.get("provider", "custom")).lower()
            return {"default": name, "active": name, "providers": {name: data}}

        if self.providers_path.exists():
            reg = json.loads(self.providers_path.read_text(encoding="utf-8"))
            reg.setdefault("default", DEFAULT_PROVIDER)
            reg.setdefault("active", reg["default"])
            reg.setdefault("providers", {})
            return reg

        if LEGACY_ENDPOINT_PATH.exists():
            data = json.loads(LEGACY_ENDPOINT_PATH.read_text(encoding="utf-8"))
            name = str(data.get("provider", DEFAULT_PROVIDER)).lower()
            return {"default": DEFAULT_PROVIDER, "active": name, "providers": {name: data}}

        base_url = os.environ.get("LLM_BASE_URL", "").rstrip("/")
        api_key = os.environ.get("LLM_API_KEY", "")
        model = os.environ.get("LLM_MODEL", "qwen3-14b-abliterated")
        if base_url and api_key:
            return {
                "default": "env",
                "active": "env",
                "providers": {"env": {"base_url": base_url, "api_key": api_key, "model": model}},
            }

        return {"default": DEFAULT_PROVIDER, "active": DEFAULT_PROVIDER, "providers": {}}

    def save_registry(self, registry: dict[str, Any]) -> None:
        """Persist provider registry to disk."""
        self.providers_path.parent.mkdir(parents=True, exist_ok=True)
        self.providers_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")

    def register_endpoint(
        self,
        endpoint: dict[str, Any],
        provider_name: str | None = None,
        set_active: bool = False,
        set_default: bool = False,
    ) -> dict[str, Any]:
        """Insert or update a provider endpoint while preserving Kaggle as default."""
        name = str(provider_name or endpoint.get("provider") or DEFAULT_PROVIDER).lower()
        reg = self.load_registry()
        reg.setdefault("providers", {})[name] = endpoint
        reg.setdefault("default", DEFAULT_PROVIDER)
        if set_default:
            reg["default"] = name
        if set_active or "active" not in reg:
            reg["active"] = name if set_active else reg.get("default", DEFAULT_PROVIDER)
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

    def push_kaggle_kernel(self) -> dict[str, Any]:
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
        nb_text = (KAGGLE_NOTEBOOK_DIR / meta["code_file"]).read_text(encoding="utf-8")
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
            "kernelExecutionType": "SaveAndRunAll",
        }
        resp = httpx.post(
            "https://www.kaggle.com/api/v1/kernels/push",
            json=payload,
            headers=headers,
            auth=basic,
            timeout=60.0,
        )
        if resp.status_code >= 400:
            return {"ok": False, "detail": f"HTTP {resp.status_code}: {resp.text}"}
        return {
            "ok": True,
            "kernel_ref": kernel_ref,
            "url": f"https://www.kaggle.com/code/{kernel_ref}",
        }

    def boot_kaggle(self, timeout_seconds: int = 240) -> dict[str, Any]:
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

        headers, basic = self._kaggle_auth()
        self.booting_provider = "kaggle"
        self.boot_error = None
        previous_started_at = kaggle_ep.get("started_at")
        try:
            push_res = self.push_kaggle_kernel()
            if not push_res.get("ok"):
                self.boot_error = push_res["detail"]
                return {"ok": False, "detail": self.boot_error}
            k_user, k_slug = push_res["kernel_ref"].split("/", 1)

            deadline = time.time() + timeout_seconds
            endpoint_datasets = _kaggle_endpoint_datasets()
            while time.time() < deadline:
                st_resp = httpx.get(
                    "https://www.kaggle.com/api/v1/kernels/status",
                    params={"userName": k_user, "kernelSlug": k_slug},
                    headers=headers,
                    auth=basic,
                    timeout=15.0,
                )
                if st_resp.status_code == 200:
                    k_status = st_resp.json().get("status", "")
                    if k_status in ("ERROR", "CANCEL_ACKNOWLEDGED"):
                        self.boot_error = f"Kaggle notebook exited with status: {k_status}"
                        return {"ok": False, "detail": self.boot_error}
                sync_res = self.sync_from_kaggle({"kaggle": endpoint_datasets["kaggle"]})
                if sync_res.get("kaggle", {}).get("ok"):
                    new_ep = self.load_registry().get("providers", {}).get("kaggle", {})
                    if new_ep.get("started_at") != previous_started_at and self.check_health(new_ep, timeout=3.0):
                        return {"ok": True, "already_online": False, "base_url": new_ep.get("base_url")}
                time.sleep(8)

            self.boot_error = "Timed out waiting for Kaggle server to publish a live endpoint."
            return {"ok": False, "detail": self.boot_error}
        except Exception as exc:
            self.boot_error = str(exc)
            return {"ok": False, "detail": self.boot_error}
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
                    results[name] = {"ok": False, "detail": f"HTTP {resp.status_code}: {resp.text[:200]}"}
                    continue
                endpoint = resp.json()
                self.register_endpoint(endpoint, provider_name=name)
                results[name] = {"ok": True, "dataset": slug}
            except Exception as exc:
                results[name] = {"ok": False, "detail": str(exc)}
        return results

    def shutdown_provider(self, name: str, timeout: float = 10.0) -> dict[str, Any]:
        """Attempt remote shutdown via /admin/shutdown and verify provider goes offline."""
        reg = self.load_registry()
        providers = reg.get("providers", {})
        if name not in providers:
            raise ProviderError(f"Unknown provider '{name}'.")

        ep = providers[name]
        if not self.check_health(ep, timeout=3.0):
            return {"ok": True, "already_offline": True, "detail": "Provider is already offline."}

        base_url = ep["base_url"].rstrip("/")
        origin = base_url[:-3] if base_url.endswith("/v1") else base_url
        headers = {"Authorization": f"Bearer {ep.get('api_key', '')}"}

        try:
            resp = httpx.post(f"{origin}/admin/shutdown", headers=headers, timeout=timeout)
            if resp.status_code in (200, 202, 204):
                still_online = self.check_health(ep, timeout=2.0)
                return {
                    "ok": not still_online,
                    "already_offline": False,
                    "detail": "Shutdown accepted." if not still_online else "Shutdown accepted; still draining.",
                }
            return {
                "ok": False,
                "already_offline": False,
                "detail": f"Remote shutdown returned HTTP {resp.status_code}; stop it manually in {name} UI.",
            }
        except Exception as exc:
            return {
                "ok": False,
                "already_offline": False,
                "detail": f"Remote shutdown unavailable ({exc}); stop it manually in {name} UI.",
            }

    def switch_provider(self, target: str, strict_exclusive: bool = True) -> SwitchResult:
        """Switch active session provider, enforcing that no other provider stays online."""
        target = target.lower()
        reg = self.load_registry()
        providers = reg.get("providers", {})
        if target not in providers:
            available = ", ".join(sorted(providers)) or "none"
            raise ProviderError(f"Unknown provider '{target}'. Available: {available}")

        shutdown_report: dict[str, dict[str, Any]] = {}
        for other_name, other_ep in providers.items():
            if other_name == target:
                continue
            if self.check_health(other_ep, timeout=3.0):
                outcome = self.shutdown_provider(other_name)
                shutdown_report[other_name] = outcome
                if strict_exclusive and not outcome["ok"]:
                    raise ProviderError(
                        f"Cannot switch to '{target}': '{other_name}' is still ONLINE "
                        f"({outcome['detail']})."
                    )

        reg["active"] = target
        self.save_registry(reg)
        return SwitchResult(
            active=target,
            default=reg.get("default", DEFAULT_PROVIDER),
            shutdown=shutdown_report,
        )

    def resolve_endpoint(
        self, provider: str | None = None, config_path: Path | None = None
    ) -> tuple[str, dict[str, Any]]:
        """Resolve (provider_name, endpoint_dict) using explicit provider or session active."""
        reg = self.load_registry(config_path=config_path)
        providers = reg.get("providers", {})
        if not providers:
            raise ProviderError("No providers configured. Register an endpoint first.")
        chosen = (provider or reg.get("active") or reg.get("default") or DEFAULT_PROVIDER).lower()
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
        fallback: bool = False,
        config_path: Path | None = None,
    ) -> tuple[str, str]:
        """Send a non-streaming chat completion request, optionally failing over."""
        reg = self.load_registry(config_path=config_path)
        chosen, _ = self.resolve_endpoint(provider=provider, config_path=config_path)
        order = [chosen]
        if fallback:
            order.extend(p for p in reg["providers"] if p != chosen)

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
