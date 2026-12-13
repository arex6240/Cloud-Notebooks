"""Modal serverless GPU inference server for Qwen3-14B Abliterated (GGUF).

Deploy once with:
    modal token new
    modal secret create cloud-notebooks-auth LLM_API_KEY=sk-modal-<your-secret>
    modal deploy src/resources/modal_server.py
"""

import os
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

APP_NAME = "cloud-notebooks-llm"
MODEL_REPO = "bartowski/mlabonne_Qwen3-14B-abliterated-GGUF"
MODEL_FILE = "mlabonne_Qwen3-14B-abliterated-Q4_K_M.gguf"
MODEL_ALIAS = "qwen3-14b-abliterated"
MODEL_DIR = Path("/models")
LLAMA_PORT = 8001
CTX_SIZE = int(os.environ.get("CTX_SIZE", "16384"))

app = modal.App(APP_NAME)
volume = modal.Volume.from_name("cloud-notebooks-models", create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-runtime-ubuntu24.04", add_python="3.11")
    .apt_install("curl", "ca-certificates", "tar", "libgomp1")
    .pip_install("fastapi>=0.115", "httpx>=0.27", "uvicorn>=0.30", "huggingface_hub>=0.25", "hf_transfer>=0.1.8")
    .run_commands(
        "python3 -c \""
        "import json, tarfile, urllib.request, shutil; from pathlib import Path; "
        "b = Path('/opt/llama_bin'); b.mkdir(parents=True, exist_ok=True); "
        "rels = json.loads(urllib.request.urlopen(urllib.request.Request('https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10', headers={'User-Agent': 'Mozilla/5.0'})).read()); "
        "picked = next((r for r in rels if any('bin-ubuntu-cuda-12.' in a['name'] and a['name'].endswith('.tar.gz') for a in r.get('assets', []))), None); "
        "assert picked, 'No CUDA release found'; "
        "assets = {a['name']: a['browser_download_url'] for a in picked['assets']}; "
        "matches = [n for n in assets if ('bin-ubuntu-cuda-12.' in n) and n.endswith('.tar.gz')]; "
        "[ (urllib.request.urlretrieve(assets[n], f'/tmp/{n}'), tarfile.open(f'/tmp/{n}', 'r:gz').extractall(b)) for n in matches ]; "
        "[shutil.copy2(p, b / p.name) for p in b.rglob('*') if p.is_file() and (p.name == 'llama-server' or '.so' in p.name) and p.parent != b]; "
        "(b / 'llama-server').chmod(0o755)"
        "\" && LD_LIBRARY_PATH=/opt/llama_bin /opt/llama_bin/llama-server --version"
    )
)


@app.cls(
    image=image,
    gpu="L4",
    volumes={str(MODEL_DIR): volume},
    secrets=[modal.Secret.from_name("cloud-notebooks-auth")],
    scaledown_window=300,
    timeout=600,
)
@modal.concurrent(max_inputs=8)
class ModelServer:
    @modal.enter()
    def start_llama(self) -> None:
        model_path = MODEL_DIR / MODEL_FILE
        if not model_path.exists():
            os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
            from huggingface_hub import hf_hub_download

            hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE, local_dir=str(MODEL_DIR))
            volume.commit()

        env = {**os.environ, "LD_LIBRARY_PATH": f"/opt/llama_bin:{os.environ.get('LD_LIBRARY_PATH', '')}"}
        self.api_key = os.environ["LLM_API_KEY"].strip()
        cmd = [
            "/opt/llama_bin/llama-server",
            "--model", str(model_path),
            "--alias", MODEL_ALIAS,
            "--host", "127.0.0.1",
            "--port", str(LLAMA_PORT),
            "--n-gpu-layers", "99",
            "--ctx-size", str(CTX_SIZE),
            "--jinja",
            "--api-key", self.api_key,
        ]
        self.proc = subprocess.Popen(cmd, env=env)
        for _ in range(180):
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early with code {self.proc.returncode}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{LLAMA_PORT}/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except Exception:
                time.sleep(1)
        raise TimeoutError("Timed out waiting for llama-server /health")

    @modal.exit()
    def stop_llama(self) -> None:
        if getattr(self, "proc", None) and self.proc.poll() is None:
            self.proc.terminate()

    @modal.asgi_app()
    def web(self):
        import threading
        import httpx
        from starlette.applications import Starlette
        from starlette.responses import JSONResponse, Response, StreamingResponse
        from starlette.routing import Route

        upstream = f"http://127.0.0.1:{LLAMA_PORT}"
        api_key = self.api_key
        proc = getattr(self, "proc", None)

        async def health(_request):
            return JSONResponse({"status": "ok"})

        async def shutdown(request):
            if request.headers.get("authorization") != f"Bearer {api_key}":
                return JSONResponse({"detail": "Unauthorized"}, status_code=401)

            def _exit():
                if proc and proc.poll() is None:
                    proc.terminate()
                os._exit(0)

            threading.Timer(0.3, _exit).start()
            return JSONResponse({"shutdown_requested": True})

        async def proxy(request):
            if request.headers.get("authorization") != f"Bearer {api_key}":
                return JSONResponse({"detail": "Unauthorized"}, status_code=401)
            path = request.path_params.get("path", "")
            url = f"{upstream}/{path}"
            if request.url.query:
                url += f"?{request.url.query}"
            headers = {k: v for k, v in request.headers.items() if k.lower() != "host"}
            body = await request.body()
            client = httpx.AsyncClient(timeout=300.0)
            req = client.build_request(request.method, url, headers=headers, content=body)
            resp = await client.send(req, stream=True)
            if "text/event-stream" in resp.headers.get("content-type", ""):
                async def iter_bytes():
                    try:
                        async for chunk in resp.aiter_bytes():
                            yield chunk
                    finally:
                        await resp.aclose()
                        await client.aclose()

                return StreamingResponse(iter_bytes(), status_code=resp.status_code, media_type="text/event-stream")
            try:
                content = await resp.aread()
            finally:
                await resp.aclose()
                await client.aclose()
            return Response(content=content, status_code=resp.status_code, media_type=resp.headers.get("content-type"))

        return Starlette(routes=[
            Route("/health", health, methods=["GET"]),
            Route("/admin/shutdown", shutdown, methods=["POST"]),
            Route("/{path:path}", proxy, methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"]),
        ])
