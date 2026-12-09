"""One-command bootstrap and diagnostic CLI for Cloud-Notebooks."""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable

import httpx

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.manager import (
    DEFAULT_PROVIDER,
    DEFAULT_PROVIDERS_PATH,
    KAGGLE_NOTEBOOK_DIR,
    ROOT_DIR,
    ProviderManager,
)

DEFAULT_ENV_PATH = ROOT_DIR / ".env"
DEFAULT_METADATA_PATH = KAGGLE_NOTEBOOK_DIR / "kernel-metadata.json"
DEFAULT_TEMPLATE_PATH = KAGGLE_NOTEBOOK_DIR / "kernel-metadata.template.json"

PLACEHOLDER_VALUES = {
    "",
    "your-kaggle-username",
    "your-kaggle-api-token",
}

DEFAULTS = {
    "KAGGLE_KERNEL_SLUG": "qwen3-14b-abliterated-server",
    "KAGGLE_MODEL_SLUG": "qwen3-14b-abliterated-gguf",
    "KAGGLE_ENDPOINT_DATASET": "cloud-llm-endpoint",
    "KAGGLE_COLAB_ENDPOINT_DATASET": "cloud-llm-endpoint-colab",
    "HOST": "127.0.0.1",
    "PORT": "8787",
}

ORDERED_ENV_KEYS = (
    "KAGGLE_USERNAME",
    "KAGGLE_API_TOKEN",
    "KAGGLE_KEY",
    "KAGGLE_KERNEL_SLUG",
    "KAGGLE_MODEL_SLUG",
    "KAGGLE_ENDPOINT_DATASET",
    "KAGGLE_COLAB_ENDPOINT_DATASET",
    "HOST",
    "PORT",
)


def parse_env_file(path: Path) -> dict[str, str]:
    """Read key=value pairs from a .env file without modifying os.environ."""
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            values[key] = val
    return values


def write_env_file(path: Path, values: dict[str, str]) -> None:
    """Write .env cleanly, preserving extra user variables."""
    existing = parse_env_file(path)
    merged = {**existing, **values}

    lines = ["# Kaggle authentication & namespace"]
    for key in ("KAGGLE_USERNAME", "KAGGLE_API_TOKEN", "KAGGLE_KEY"):
        if merged.get(key):
            lines.append(f"{key}={merged[key]}")

    lines.extend(["", "# Kaggle kernel, model & endpoint dataset slugs"])
    for key in (
        "KAGGLE_KERNEL_SLUG",
        "KAGGLE_MODEL_SLUG",
        "KAGGLE_ENDPOINT_DATASET",
        "KAGGLE_COLAB_ENDPOINT_DATASET",
    ):
        if merged.get(key):
            lines.append(f"{key}={merged[key]}")

    lines.extend(["", "# Local server settings"])
    for key in ("HOST", "PORT"):
        if merged.get(key):
            lines.append(f"{key}={merged[key]}")

    extras = [k for k in merged if k not in ORDERED_ENV_KEYS and merged[k]]
    if extras:
        lines.extend(["", "# Additional overrides"])
        for key in extras:
            lines.append(f"{key}={merged[key]}")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _clean(val: str | None) -> str:
    stripped = (val or "").strip()
    return "" if stripped in PLACEHOLDER_VALUES else stripped


def _read_kaggle_json_creds() -> tuple[str, str]:
    """Return (username, key) from ~/.kaggle/kaggle.json if present."""
    for p in (Path.home() / ".kaggle" / "kaggle.json", Path.home() / ".config" / "kaggle" / "kaggle.json"):
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                return _clean(data.get("username")), _clean(data.get("key"))
            except Exception:
                pass
    return "", ""


def _read_access_token_file() -> str:
    """Return token from ~/.kaggle/access_token if present."""
    for p in (Path.home() / ".kaggle" / "access_token", Path.home() / ".config" / "kaggle" / "access_token"):
        if p.exists():
            try:
                return _clean(p.read_text(encoding="utf-8"))
            except Exception:
                pass
    return ""


def generate_kernel_metadata(
    username: str,
    kernel_slug: str,
    output_path: Path = DEFAULT_METADATA_PATH,
    template_path: Path = DEFAULT_TEMPLATE_PATH,
) -> Path:
    """Generate kaggle/kernel-metadata.json from template with the user's namespace."""
    meta = json.loads(template_path.read_text(encoding="utf-8"))
    meta["id"] = f"{username}/{kernel_slug}"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return output_path


def ensure_providers_registry(
    providers_path: Path = DEFAULT_PROVIDERS_PATH,
    default_provider: str = DEFAULT_PROVIDER,
) -> bool:
    """Create .local/providers.json with empty defaults if missing. Returns True if created."""
    if providers_path.exists():
        return False
    mgr = ProviderManager(providers_path)
    mgr.save_registry({"default": default_provider, "active": default_provider, "providers": {}})
    return True


def verify_kaggle_setup(
    username: str,
    kernel_slug: str,
    dataset_slug: str,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Verify Kaggle API credentials and check whether kernel and dataset exist."""
    headers, basic = ProviderManager._kaggle_auth()
    if not (headers or basic):
        return {
            "auth_ok": False,
            "kernel_exists": False,
            "kernel_status": None,
            "dataset_exists": False,
            "network_error": "No Kaggle credentials configured.",
        }

    result: dict[str, Any] = {
        "auth_ok": False,
        "kernel_exists": False,
        "kernel_status": None,
        "dataset_exists": False,
        "network_error": None,
    }
    try:
        auth_resp = httpx.get(
            "https://www.kaggle.com/api/v1/kernels/list",
            params={"group": "profile", "pageSize": 1},
            headers=headers,
            auth=basic,
            timeout=timeout,
        )
        result["auth_ok"] = auth_resp.status_code == 200
        if not result["auth_ok"]:
            result["network_error"] = f"Kaggle auth check returned HTTP {auth_resp.status_code}"
            return result

        k_resp = httpx.get(
            "https://www.kaggle.com/api/v1/kernels/status",
            params={"userName": username, "kernelSlug": kernel_slug},
            headers=headers,
            auth=basic,
            timeout=timeout,
        )
        if k_resp.status_code == 200:
            result["kernel_exists"] = True
            result["kernel_status"] = k_resp.json().get("status")

        full_dataset = dataset_slug if "/" in dataset_slug else f"{username}/{dataset_slug}"
        d_resp = httpx.get(
            f"https://www.kaggle.com/api/v1/datasets/view/{full_dataset}",
            headers=headers,
            auth=basic,
            timeout=timeout,
        )
        result["dataset_exists"] = d_resp.status_code == 200
    except Exception as exc:
        result["network_error"] = str(exc)

    return result


def _prompt_value(
    label: str,
    default: str = "",
    secret: bool = False,
    input_fn: Callable[[str], str] = input,
    secret_fn: Callable[[str], str] = getpass.getpass,
) -> str:
    suffix = f" [{default}]" if (default and not secret) else (" [already set, Enter to keep]" if default else "")
    prompt = f"{label}{suffix}: "
    raw = secret_fn(prompt) if secret else input_fn(prompt)
    cleaned = raw.strip()
    return cleaned if cleaned else default


def run_check(
    env_path: Path = DEFAULT_ENV_PATH,
    providers_path: Path = DEFAULT_PROVIDERS_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
    offline: bool = False,
) -> int:
    """Validate local setup and optionally verify Kaggle API connectivity."""
    env_vals = parse_env_file(env_path)
    for k, v in env_vals.items():
        os.environ[k] = v

    username = _clean(env_vals.get("KAGGLE_USERNAME")) or _clean(os.environ.get("KAGGLE_USERNAME"))
    if not username:
        username, _ = _read_kaggle_json_creds()
    kernel_slug = _clean(env_vals.get("KAGGLE_KERNEL_SLUG")) or DEFAULTS["KAGGLE_KERNEL_SLUG"]
    dataset_slug = _clean(env_vals.get("KAGGLE_ENDPOINT_DATASET")) or DEFAULTS["KAGGLE_ENDPOINT_DATASET"]
    has_creds = ProviderManager.has_kaggle_creds()

    expected_id = f"{username}/{kernel_slug}" if username else ""
    meta_ok = False
    if metadata_path.exists():
        try:
            meta = json.loads(metadata_path.read_text(encoding="utf-8"))
            meta_ok = bool(expected_id and meta.get("id") == expected_id)
        except Exception:
            meta_ok = False

    providers_ok = False
    if providers_path.exists():
        try:
            reg = json.loads(providers_path.read_text(encoding="utf-8"))
            providers_ok = isinstance(reg, dict) and "providers" in reg
        except Exception:
            providers_ok = False

    print("=== Cloud-Notebooks Setup Check ===")
    print(f"- .env ({env_path}): {'OK' if env_path.exists() else 'MISSING'}")
    print(f"- KAGGLE_USERNAME: {username or 'MISSING'}")
    print(f"- Kaggle credentials: {'OK' if has_creds else 'MISSING'}")
    print(f"- kernel-metadata.json ({metadata_path}): {'OK' if meta_ok else 'NEEDS UPDATE / MISSING'}")
    print(f"- providers.json ({providers_path}): {'OK' if providers_ok else 'MISSING'}")

    ok = bool(username and has_creds and meta_ok and providers_ok)
    if not offline and has_creds and username:
        remote = verify_kaggle_setup(username, kernel_slug, dataset_slug)
        if remote["network_error"]:
            print(f"- Kaggle API check: FAILED ({remote['network_error']})")
            ok = False
        else:
            print(f"- Kaggle API auth: {'OK' if remote['auth_ok'] else 'FAILED'}")
            print(
                f"- Kaggle notebook ({expected_id}): "
                f"{'FOUND (' + str(remote['kernel_status']) + ')' if remote['kernel_exists'] else 'NOT PUSHED YET'}"
            )
            print(
                f"- Kaggle endpoint dataset ({username}/{dataset_slug}): "
                f"{'FOUND' if remote['dataset_exists'] else 'NOT CREATED YET (created on first notebook run)'}"
            )
            ok = ok and remote["auth_ok"]

    return 0 if ok else 1


def run_setup(
    *,
    env_path: Path = DEFAULT_ENV_PATH,
    providers_path: Path = DEFAULT_PROVIDERS_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
    template_path: Path = DEFAULT_TEMPLATE_PATH,
    username: str | None = None,
    token: str | None = None,
    key: str | None = None,
    kernel_slug: str | None = None,
    model_slug: str | None = None,
    endpoint_dataset: str | None = None,
    colab_dataset: str | None = None,
    non_interactive: bool = False,
    offline: bool = False,
    push: bool = False,
    wait: bool = False,
    input_fn: Callable[[str], str] = input,
    secret_fn: Callable[[str], str] = getpass.getpass,
) -> int:
    """Run interactive or non-interactive plug-and-play setup."""
    existing_env = parse_env_file(env_path)
    json_user, json_key = _read_kaggle_json_creds()
    file_token = _read_access_token_file()

    resolved_user = (
        _clean(username)
        or _clean(existing_env.get("KAGGLE_USERNAME"))
        or _clean(os.environ.get("KAGGLE_USERNAME"))
        or json_user
    )
    resolved_token = (
        _clean(token)
        or _clean(existing_env.get("KAGGLE_API_TOKEN"))
        or _clean(os.environ.get("KAGGLE_API_TOKEN"))
        or file_token
    )
    resolved_key = (
        _clean(key)
        or _clean(existing_env.get("KAGGLE_KEY"))
        or _clean(os.environ.get("KAGGLE_KEY"))
        or json_key
    )

    resolved_kernel = _clean(kernel_slug) or _clean(existing_env.get("KAGGLE_KERNEL_SLUG")) or DEFAULTS["KAGGLE_KERNEL_SLUG"]
    resolved_model = _clean(model_slug) or _clean(existing_env.get("KAGGLE_MODEL_SLUG")) or DEFAULTS["KAGGLE_MODEL_SLUG"]
    resolved_endpoint_ds = (
        _clean(endpoint_dataset)
        or _clean(existing_env.get("KAGGLE_ENDPOINT_DATASET"))
        or DEFAULTS["KAGGLE_ENDPOINT_DATASET"]
    )
    resolved_colab_ds = (
        _clean(colab_dataset)
        or _clean(existing_env.get("KAGGLE_COLAB_ENDPOINT_DATASET"))
        or DEFAULTS["KAGGLE_COLAB_ENDPOINT_DATASET"]
    )

    if not non_interactive:
        print("=== Cloud-Notebooks Setup ===")
        resolved_user = _prompt_value("Kaggle username", resolved_user, input_fn=input_fn)
        if not (resolved_token or resolved_key):
            print("Enter either a Kaggle API token (KGAT_...) or legacy key from https://www.kaggle.com/settings.")
            cred = _prompt_value(
                "Kaggle API token or key",
                "",
                secret=True,
                input_fn=input_fn,
                secret_fn=secret_fn,
            )
            if cred.startswith("KGAT_"):
                resolved_token = cred
            elif cred:
                resolved_key = cred

    if not resolved_user:
        print("Error: KAGGLE_USERNAME is required. Pass --username or run interactively.", file=sys.stderr)
        return 1

    if not (resolved_token or resolved_key):
        print(
            "Error: Kaggle credentials missing. Set --token / --key or configure ~/.kaggle/kaggle.json.",
            file=sys.stderr,
        )
        return 1

    env_updates = {
        "KAGGLE_USERNAME": resolved_user,
        "KAGGLE_KERNEL_SLUG": resolved_kernel,
        "KAGGLE_MODEL_SLUG": resolved_model,
        "KAGGLE_ENDPOINT_DATASET": resolved_endpoint_ds,
        "KAGGLE_COLAB_ENDPOINT_DATASET": resolved_colab_ds,
        "HOST": _clean(existing_env.get("HOST")) or DEFAULTS["HOST"],
        "PORT": _clean(existing_env.get("PORT")) or DEFAULTS["PORT"],
    }
    if resolved_token:
        env_updates["KAGGLE_API_TOKEN"] = resolved_token
    if resolved_key:
        env_updates["KAGGLE_KEY"] = resolved_key

    write_env_file(env_path, env_updates)
    for k, v in env_updates.items():
        os.environ[k] = v

    generate_kernel_metadata(resolved_user, resolved_kernel, output_path=metadata_path, template_path=template_path)
    created_registry = ensure_providers_registry(providers_path)

    print(f"Wrote {env_path}")
    print(f"Generated {metadata_path} (id={resolved_user}/{resolved_kernel})")
    print(
        f"{'Initialized' if created_registry else 'Kept existing'} {providers_path}"
    )

    remote: dict[str, Any] | None = None
    if not offline:
        remote = verify_kaggle_setup(resolved_user, resolved_kernel, resolved_endpoint_ds)
        if remote["network_error"]:
            print(f"Kaggle API check skipped/warning: {remote['network_error']}")
        else:
            print(f"Kaggle API auth: OK")
            print(
                f"Kaggle notebook ({resolved_user}/{resolved_kernel}): "
                f"{'FOUND (' + str(remote['kernel_status']) + ')' if remote['kernel_exists'] else 'NOT PUSHED YET'}"
            )
            print(
                f"Kaggle endpoint dataset ({resolved_user}/{resolved_endpoint_ds}): "
                f"{'FOUND' if remote['dataset_exists'] else 'NOT CREATED YET (created on first run)'}"
            )

    should_push = push
    if not should_push and not non_interactive and remote and remote.get("auth_ok") and not remote.get("kernel_exists"):
        ans = input_fn("Push and run Kaggle inference notebook now? (uses GPU quota) [y/N]: ").strip().lower()
        should_push = ans in ("y", "yes")

    if should_push:
        mgr = ProviderManager(providers_path)
        res = mgr.boot_kaggle() if wait else mgr.push_kaggle_kernel()
        if not res.get("ok"):
            print(f"Kaggle kernel push failed: {res.get('detail')}", file=sys.stderr)
            return 1
        print(f"Pushed Kaggle notebook: {res.get('url', f'https://www.kaggle.com/code/{resolved_user}/{resolved_kernel}')}")
        if wait and res.get("base_url"):
            print(f"Kaggle endpoint is ONLINE: {res['base_url']}")

    print("\nNext steps:")
    if not remote or not remote.get("kernel_exists"):
        print(
            f"1. Ensure KAGGLE_USERNAME and KAGGLE_KEY are saved and enabled under "
            f"Add-ons -> Secrets on https://www.kaggle.com/code/{resolved_user}/{resolved_kernel}"
        )
        print("2. Start the local Web UI & API: uv run cloud-llm-server")
        print("3. Or run CLI chat: uv run cloud-llm-chat")
    else:
        print("1. Start the local Web UI & API: uv run cloud-llm-server")
        print("2. Or run CLI chat: uv run cloud-llm-chat")

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Bootstrap Cloud-Notebooks (.env, Kaggle metadata, and registry).")
    parser.add_argument("--username", help="Kaggle username")
    parser.add_argument("--token", help="Kaggle API Bearer token (KGAT_...)")
    parser.add_argument("--key", help="Kaggle legacy API key")
    parser.add_argument("--kernel-slug", help="Kaggle server kernel slug")
    parser.add_argument("--model-slug", help="Kaggle model slug")
    parser.add_argument("--endpoint-dataset", help="Kaggle endpoint dataset slug")
    parser.add_argument("--colab-dataset", help="Kaggle dataset slug for Colab endpoint")
    parser.add_argument("--env-path", type=Path, default=DEFAULT_ENV_PATH, help="Path to .env file")
    parser.add_argument("--providers-path", type=Path, default=DEFAULT_PROVIDERS_PATH, help="Path to providers.json")
    parser.add_argument("--metadata-path", type=Path, default=DEFAULT_METADATA_PATH, help="Path to kernel-metadata.json")
    parser.add_argument("--non-interactive", "-y", action="store_true", help="Fail instead of prompting for missing values")
    parser.add_argument("--offline", action="store_true", help="Skip online Kaggle API verification")
    parser.add_argument("--push", action="store_true", help="Push Kaggle inference notebook via API after setup")
    parser.add_argument("--wait", action="store_true", help="When used with --push, wait for Kaggle endpoint to come online")
    parser.add_argument("--check", action="store_true", help="Validate existing configuration without writing files")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.check:
        return run_check(
            env_path=args.env_path,
            providers_path=args.providers_path,
            metadata_path=args.metadata_path,
            offline=args.offline,
        )
    return run_setup(
        env_path=args.env_path,
        providers_path=args.providers_path,
        metadata_path=args.metadata_path,
        username=args.username,
        token=args.token,
        key=args.key,
        kernel_slug=args.kernel_slug,
        model_slug=args.model_slug,
        endpoint_dataset=args.endpoint_dataset,
        colab_dataset=args.colab_dataset,
        non_interactive=args.non_interactive,
        offline=args.offline,
        push=args.push,
        wait=args.wait,
    )


if __name__ == "__main__":
    raise SystemExit(main())
