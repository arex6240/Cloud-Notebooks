"""CLI client for private Qwen3-14B across Kaggle and Colab."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.manager import DEFAULT_PROVIDERS_PATH, ProviderError, ProviderManager


def print_status(manager: ProviderManager, active: str) -> None:
    """Print online/offline status for all registered providers."""
    info = manager.status()
    for name, ep in info["providers"].items():
        marker = "*" if name == active else " "
        state = "ONLINE" if ep["online"] else "OFFLINE"
        print(f" {marker} {name:<8} [{state}] {ep['base_url']} (model={ep['model']})")


def main() -> int:
    parser = argparse.ArgumentParser(description="Query private Qwen3-14B across Kaggle/Colab.")
    parser.add_argument("--providers", type=Path, default=DEFAULT_PROVIDERS_PATH, help="Path to providers.json")
    parser.add_argument("--config", type=Path, help="Single-provider endpoint.json")
    parser.add_argument("--register", type=Path, help="Register an endpoint.json into providers.json and exit")
    parser.add_argument("--provider", type=str, help="Provider name to use (e.g. kaggle or colab)")
    parser.add_argument("--fallback", action="store_true", help="Auto-fallback to another provider if primary fails")
    parser.add_argument("--status", action="store_true", help="Check online status of registered providers and exit")
    parser.add_argument("--prompt", type=str, help="Single-turn prompt; omit for interactive REPL")
    parser.add_argument("--system", type=str, default="", help="Optional system prompt")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.7)
    args = parser.parse_args()

    manager = ProviderManager(args.providers)

    if args.register:
        reg = manager.register_endpoint_file(args.register, provider_name=args.provider)
        print(f"Registered providers in {args.providers}: {', '.join(reg['providers'])} (default={reg['default']})")
        return 0

    try:
        active, _ = manager.resolve_endpoint(provider=args.provider, config_path=args.config)
    except ProviderError as exc:
        raise SystemExit(str(exc)) from exc

    if args.status:
        print_status(manager, active)
        return 0

    history: list[dict[str, str]] = []
    if args.system:
        history.append({"role": "system", "content": args.system})

    if args.prompt:
        history.append({"role": "user", "content": args.prompt})
        used, reply = manager.chat_completion(
            history,
            provider=active,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            fallback=args.fallback,
            config_path=args.config,
        )
        print(f"[{used}] {reply}")
        return 0

    print("Commands: /use <provider>, /status, exit")
    print_status(manager, active)
    while True:
        try:
            raw = input(f"\n[{active}] You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not raw:
            continue
        if raw.lower() in {"exit", "quit"}:
            return 0
        if raw == "/status":
            print_status(manager, active)
            continue
        if raw.startswith("/use "):
            target = raw[5:].strip().lower()
            try:
                res = manager.switch_provider(target, strict_exclusive=True)
                active = res.active
                print(f"Switched session provider to '{active}'.")
            except ProviderError as exc:
                print(f"Switch blocked: {exc}")
            continue

        history.append({"role": "user", "content": raw})
        used, reply = manager.chat_completion(
            history,
            provider=active,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            fallback=args.fallback,
            config_path=args.config,
        )
        history.append({"role": "assistant", "content": reply})
        print(f"\n[{used}] Model> {reply}")


if __name__ == "__main__":
    sys.exit(main())
