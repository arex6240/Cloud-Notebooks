# Cloud-Notebooks — Private Uncensored LLM

Run and serve a private **Qwen3-14B Abliterated (`Q4_K_M`, 8.38 GB)** model on cloud GPUs without storing model weights on your PC.

## Project Structure

- `kaggle/kaggle_model_uploader.ipynb` — One-time uploader that pulls `bartowski/mlabonne_Qwen3-14B-abliterated-GGUF` directly inside Kaggle and saves it to your Private Kaggle Model (`<your-kaggle-username>/qwen3-14b-abliterated-gguf`).
- `kaggle/kaggle_inference_server.ipynb` — Serves the private model on Kaggle `GPU T4 x2` using `llama.cpp` (`llama-server`) with an OpenAI-compatible `/v1` API exposed via a Cloudflare Quick Tunnel, and publishes the live endpoint to your Private Kaggle Dataset (`<your-kaggle-username>/cloud-llm-endpoint`).
- `src/setup.py` — One-command setup and diagnostic CLI (`cloud-llm-init`).
- `src/server.py` — Local FastAPI backend + Web UI (`cloud-llm-server`).
- `src/client.py` — Minimal OpenAI-compatible CLI client for single prompts and interactive chat (`cloud-llm-chat`).
- `colab-mcp/` — Optional upstream Colab MCP server (`https://github.com/googlecolab/colab-mcp.git`).
- `.local/endpoint.json` — Local cache of the active tunnel URL and per-session API key (git-ignored).

---

## Quickstart

```powershell
# 1. Install dependencies (with uv, or use: pip install -e .)
uv sync

# 2. Configure .env, generate kaggle/kernel-metadata.json, and verify Kaggle auth
uv run cloud-llm-init
# Optional: push & start the Kaggle notebook immediately:
# uv run cloud-llm-init --push
# Optional: validate an existing setup:
# uv run cloud-llm-init --check

# 3. Start the local Web UI & API server (http://127.0.0.1:8787)
uv run cloud-llm-server
```

---

## Turning the Kaggle Server On & Off

### Turn On
1. Run `uv run cloud-llm-init` (or copy `.env.example` to `.env` and fill in your `KAGGLE_USERNAME` and `KAGGLE_API_TOKEN`).
2. Open `https://www.kaggle.com/code/<your-kaggle-username>/qwen3-14b-abliterated-server` (or push it with `uv run cloud-llm-init --push`).
3. Click **Save Version → Save & Run All** (ensure **GPU T4 x2** and **Internet** are enabled, and `KAGGLE_USERNAME` / `KAGGLE_KEY` are toggled on under **Add-ons → Secrets**).
4. Wait ~1–2 minutes for `llama-server` and `cloudflared` to boot. The live URL and API key are automatically published to `<your-kaggle-username>/cloud-llm-endpoint`.

*(Or ask your AI assistant: **"start the Kaggle server"**.)*

### Turn Off (Saves GPU Quota)
- **Manual stop in Kaggle UI:** Open the notebook → click **Active Events** (bottom-left) or the **Running** indicator → click **Cancel**.
- **Auto-stop:** The server automatically shuts down after `KEEP_ALIVE_MINUTES = 30` (adjustable in the last cell of `kaggle/kaggle_inference_server.ipynb`).

*(Or ask your AI assistant: **"stop the Kaggle server"**.)*

---

## Using the Model from Your PC

### Interactive Chat (REPL)
```powershell
uv run cloud-llm-chat --config .local/endpoint.json
```

### Single Prompt
```powershell
uv run cloud-llm-chat --config .local/endpoint.json --prompt "Your prompt here"
```

### Optional Flags
- `--system "..."` — Set a custom system prompt.
- `--max-tokens 1024` — Max output tokens.
- `--temperature 0.7` — Sampling temperature.

### Environment Variables (Alternative to `--config`)
You can also point any OpenAI-compatible SDK or `client.py` at the server using:
- `LLM_BASE_URL` = `https://<tunnel-id>.trycloudflare.com/v1`
- `LLM_API_KEY` = `<session-api-key>`
- `LLM_MODEL` = `qwen3-14b-abliterated`
