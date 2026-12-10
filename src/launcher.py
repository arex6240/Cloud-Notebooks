"""Run first-time setup if needed, then open the local web app."""

from __future__ import annotations

import contextlib
import io
import os
import threading
import time
import urllib.error
import urllib.request
import webbrowser

from src.setup import run_check, run_setup


def _open_when_ready(url: str) -> None:
    for _ in range(60):
        try:
            with urllib.request.urlopen(url + "/health", timeout=1) as response:
                if response.status == 200:
                    webbrowser.open(url)
                    return
        except (OSError, urllib.error.URLError):
            time.sleep(0.5)
    print(f"Could not open the app automatically. Visit {url} after the server starts.")


def main() -> None:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        ready = run_check(offline=True) == 0
    if not ready:
        print("First-time setup is required. You can rerun it later with cloud-llm-init.")
        try:
            if run_setup() != 0:
                raise SystemExit(1)
        except (EOFError, KeyboardInterrupt):
            raise SystemExit("Setup cancelled. Run the launcher again to resume.")
    from src.server import main as run_server

    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8787"))
    display_host = "[::1]" if host == "::1" else host
    url = f"http://{display_host}:{port}"
    print(f"Opening {url}. Use Start and Stop in the app to manage the Kaggle session.")
    threading.Thread(target=_open_when_ready, args=(url,), daemon=True).start()
    run_server()


if __name__ == "__main__":
    main()
