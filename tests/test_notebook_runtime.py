"""Exercise the notebook's embedded shutdown and watchdog behavior locally."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import uvicorn
from fastapi.testclient import TestClient

from src.manager import KAGGLE_NOTEBOOK_DIR


def test_remote_shutdown_waits_for_an_active_request(tmp_path: Path, monkeypatch) -> None:
    notebook = json.loads((KAGGLE_NOTEBOOK_DIR / "kaggle_inference_server.ipynb").read_text(encoding="utf-8"))
    cell = ast.parse("".join(notebook["cells"][3]["source"]))
    proxy_source = next(node.args[0].value for node in ast.walk(cell)
                        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "write_text" and node.args and isinstance(node.args[0], ast.Constant))
    activity = tmp_path / "activity"
    active = tmp_path / "active"
    shutdown = tmp_path / "shutdown.flag"
    proxy_source = proxy_source.replace("/tmp/cloud-llm-activity", activity.as_posix())
    proxy_source = proxy_source.replace("/tmp/cloud-llm-active", active.as_posix())
    proxy_source = proxy_source.replace("/tmp/shutdown.flag", shutdown.as_posix())
    for key, value in {"LLAMA_PORT": "8001", "PROXY_PORT": "8000", "LLM_API_KEY": "test-key",
                       "CLOUD_IDLE_TIMEOUT_SECONDS": "0", "CLOUD_MAX_SESSION_SECONDS": "60"}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: None)
    namespace: dict = {}
    exec(compile(proxy_source, "control_proxy.py", "exec"), namespace)
    client = TestClient(namespace["app"])
    assert client.post("/admin/shutdown").status_code == 401
    marker = active / "request"
    marker.touch()
    assert client.post("/admin/shutdown", headers={"Authorization": "Bearer test-key"}).status_code == 200
    assert shutdown.exists() and marker.exists()

    class Process:
        terminated = False
        def poll(self):
            return None
        def terminate(self):
            self.terminated = True

    processes = [Process(), Process(), Process()]
    class Clock:
        def monotonic(self):
            return 0
        def sleep(self, _seconds):
            assert not any(p.terminated for p in processes)
            marker.unlink()

    runtime = {"os": namespace["os"], "Path": Path, "time": Clock(), "SHUTDOWN_FLAG": shutdown,
               "proxy_proc": processes[0], "server_proc": processes[1], "tunnel_proc": processes[2]}
    final_cell = "".join(notebook["cells"][-1]["source"])
    final_cell = final_cell.replace("/tmp/cloud-llm-activity", activity.as_posix())
    final_cell = final_cell.replace("/tmp/cloud-llm-active", active.as_posix())
    exec(compile(final_cell, "watchdog", "exec"), runtime)
    assert all(p.terminated for p in processes)


def test_notebook_tunnel_supports_named_tunnel_and_quick_retries(tmp_path: Path, monkeypatch) -> None:
    notebook = json.loads((KAGGLE_NOTEBOOK_DIR / "kaggle_inference_server.ipynb").read_text(encoding="utf-8"))
    for idx, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]), filename=f"cell_{idx}")

    cell_src = "".join(notebook["cells"][3]["source"])
    start_idx = cell_src.index("def _read_optional_secret")
    end_idx = cell_src.index("tunnel_proc, TUNNEL_URL = start_tunnel()")
    tunnel_code = (
        cell_src[start_idx:end_idx]
        .replace("/tmp/cloudflared.log", (tmp_path / "cloudflared.log").as_posix())
        .replace("/tmp/ngrok.log", (tmp_path / "ngrok.log").as_posix())
    )

    import io
    import os
    import re
    import time

    log_path = tmp_path / "cloudflared.log"
    shutdown = tmp_path / "shutdown.flag"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "ngrok").write_text("", encoding="utf-8")

    class FakeClock:
        def sleep(self, _seconds: float) -> None:
            pass

    class FakeSubprocess:
        STDOUT = -2

        def __init__(self, behaviors):
            self.behaviors = list(behaviors)
            self.calls = []

        def Popen(self, cmd, stdout=None, stderr=None, env=None):
            self.calls.append((cmd, env))
            behavior = self.behaviors.pop(0)

            class Proc:
                def poll(self_inner):
                    return behavior(log_path)

                def terminate(self_inner):
                    pass

            return Proc()

    class FakeUrllibRequest:
        def __init__(self, response_data):
            self.response_data = response_data

        def urlopen(self, _url, timeout=2):
            payload = json.dumps(self.response_data).encode()
            return io.BytesIO(payload)

    class FakeUrllib:
        def __init__(self, response_data):
            self.request = FakeUrllibRequest(response_data)

    # 1. ngrok mode when NGROK_AUTHTOKEN is set
    monkeypatch.setenv("NGROK_AUTHTOKEN", "ngrok-tok")
    sub_ngrok = FakeSubprocess([lambda _p: None])
    ns_ngrok = {
        "os": os, "re": re, "json": json, "time": FakeClock(), "Path": Path, "subprocess": sub_ngrok,
        "urllib": FakeUrllib({"tunnels": [{"public_url": "https://abc123.ngrok-free.app"}]}),
        "BIN_DIR": bin_dir, "CLOUDFLARED_BIN": bin_dir / "cloudflared", "PORT": 8000, "SHUTDOWN_FLAG": shutdown,
    }
    exec(compile(tunnel_code, "tunnel", "exec"), ns_ngrok)
    _, ngrok_url = ns_ngrok["start_tunnel"]()
    assert ngrok_url == "https://abc123.ngrok-free.app"
    assert sub_ngrok.calls[0][1]["NGROK_AUTHTOKEN"] == "ngrok-tok"
    if ns_ngrok.get("tunnel_log"):
        ns_ngrok["tunnel_log"].close()

    # 2. ngrok failure falls back to Cloudflare Quick Tunnel
    sub_fallback = FakeSubprocess([
        lambda _p: 1,
        lambda p: (p.write_text("https://fallback-ok.trycloudflare.com\n"), None)[1],
    ])
    ns_ngrok["subprocess"] = sub_fallback
    _, fallback_url = ns_ngrok["start_tunnel"]()
    assert fallback_url == "https://fallback-ok.trycloudflare.com"
    if ns_ngrok.get("tunnel_log"):
        ns_ngrok["tunnel_log"].close()

    # 3. Named Cloudflare tunnel mode with token + URL
    monkeypatch.delenv("NGROK_AUTHTOKEN", raising=False)
    monkeypatch.setenv("CLOUDFLARE_TUNNEL_TOKEN", "tok-123")
    monkeypatch.setenv("CLOUDFLARE_TUNNEL_URL", "https://llm.example.com/")
    sub = FakeSubprocess([lambda p: (p.write_text("Registered tunnel connection\n"), None)[1]])
    ns = {"os": os, "re": re, "json": json, "time": FakeClock(), "Path": Path, "subprocess": sub,
          "BIN_DIR": bin_dir, "CLOUDFLARED_BIN": bin_dir / "cloudflared", "PORT": 8000, "SHUTDOWN_FLAG": shutdown}
    exec(compile(tunnel_code, "tunnel", "exec"), ns)
    proc, url = ns["start_tunnel"]()
    assert url == "https://llm.example.com"
    assert "--token" in sub.calls[0][0]
    if ns.get("tunnel_log"):
        ns["tunnel_log"].close()

    # 4. Quick tunnel retries after a 429 early exit and succeeds
    monkeypatch.delenv("CLOUDFLARE_TUNNEL_TOKEN", raising=False)
    monkeypatch.delenv("CLOUDFLARE_TUNNEL_URL", raising=False)
    sub2 = FakeSubprocess([
        lambda p: (p.write_text("quick tunnel provisioning failed with status 429"), 1)[1],
        lambda p: (p.write_text("https://retry-ok.trycloudflare.com\n"), None)[1],
    ])
    ns["subprocess"] = sub2
    proc2, url2 = ns["start_tunnel"]()
    assert url2 == "https://retry-ok.trycloudflare.com"
    assert len(sub2.calls) == 2
    if ns.get("tunnel_log"):
        ns["tunnel_log"].close()
