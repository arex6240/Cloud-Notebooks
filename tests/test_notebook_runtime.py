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
