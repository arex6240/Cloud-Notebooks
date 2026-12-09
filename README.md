# Cloud-Notebooks — Private Uncensored LLM

Run and serve a private **Qwen3-14B Abliterated (`Q4_K_M`, 8.38 GB)** model on free **Kaggle (`GPU T4 x2`)** and **Google Colab (`T4`)** cloud GPUs with a local Web UI, CLI client, and OpenAI-compatible `/v1` API — without storing model weights on your PC.

## Prerequisites

- **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/) (or `pip`)
- A **Kaggle account** (with API token/key from `https://www.kaggle.com/settings`) and/or a **Google Colab account**

---

## Project Structure

- `kaggle/kaggle_model_uploader.ipynb` — Optional one-time uploader that mirrors `bartowski/mlabonne_Qwen3-14B-abliterated-GGUF` directly into your Private Kaggle Model (`<your-kaggle-username>/qwen3-14b-abliterated-gguf`).
- `kaggle/kaggle_inference_server.ipynb` — Serves the model on Kaggle `GPU T4 x2` via `llama.cpp` (`llama-server`) + Cloudflare Quick Tunnel, and publishes the live endpoint to your Private Kaggle Dataset (`<your-kaggle-username>/cloud-llm-endpoint`).
- `colab/colab_inference_server.ipynb` — Serves the model on Google Colab `T4` (pulls from your Private Kaggle Model when Colab Secrets are set, or falls back to Hugging Face) and publishes to `<your-kaggle-username>/cloud-llm-endpoint-colab`.
- `src/setup.py` — One-command setup and diagnostic CLI (`cloud-llm-init`).
- `src/server.py` — Local FastAPI backend + Web UI (`cloud-llm-server`).
- `src/client.py` — OpenAI-compatible CLI client for single prompts and interactive chat (`cloud-llm-chat`).
- `colab-mcp/` — Optional upstream Colab MCP server (`https://github.com/googlecolab/colab-mcp.git`).
- `.local/providers.json` — Local registry of active provider endpoints (git-ignored).

---

## Quickstart

```bash
# 1. Clone the repo (include --recurse-submodules if you plan to use colab-mcp)
git clone https://github.com/arex6240/Cloud-Notebooks.git
cd Cloud-Notebooks

# 2. Install dependencies
uv sync

# 3. Configure .env, generate kaggle/kernel-metadata.json, and verify Kaggle auth
uv run cloud-llm-init
# Optional: push & start the Kaggle notebook immediately:
# uv run cloud-llm-init --push
# Optional: validate an existing setup:
# uv run cloud-llm-init --check

# 4. Start the local Web UI & API server (http://127.0.0.1:8787)
uv run cloud-llm-server
```

> **Note:** On first Kaggle setup, open `https://www.kaggle.com/code/<your-kaggle-username>/qwen3-14b-abliterated-server` and enable `KAGGLE_USERNAME` and `KAGGLE_KEY` under **Add-ons → Secrets** so the remote notebook can automatically publish its live tunnel URL to your private dataset.

---

## Turning Cloud Providers On & Off

### Kaggle (Supports Headless Auto-Boot)
- **Start:** Opening the Web UI (`uv run cloud-llm-server`) automatically boots Kaggle when `AUTO_BOOT=1` (default) and Kaggle credentials are present, or click **Boot** in the sidebar. You can also run **Save Version → Save & Run All** in Kaggle UI (with **GPU T4 x2** and **Internet** enabled).
- **Stop (saves GPU quota):** Click **Off** in the sidebar, stop the local server (`SHUTDOWN_ON_EXIT=1`), wait for idle auto-shutdown (`AUTO_SHUTDOWN_SECONDS=90`), or cancel the active session in Kaggle UI. The notebook also auto-exits after `KEEP_ALIVE_MINUTES = 30`.

### Google Colab (Manual Tab Boot + Exclusive Switching)
- Open `colab/colab_inference_server.ipynb` in Google Colab with a **T4 GPU** runtime and run all cells.
- Add `KAGGLE_USERNAME` and `KAGGLE_KEY` in **Colab Secrets** for automatic endpoint sync, or paste the printed JSON into the Web UI's **Register Endpoint** modal (or run `uv run cloud-llm-chat --register endpoint.json`).
- Switching between `kaggle` and `colab` in the Web UI shuts down the active provider first so you don't burn two GPU quotas at once.

---

## Using the CLI & OpenAI-Compatible API

### Interactive Chat (REPL)
```bash
uv run cloud-llm-chat
```

### Single Prompt
```bash
uv run cloud-llm-chat --prompt "Your prompt here"
```

### Optional Flags
- `--provider kaggle|colab` — Target a specific registered provider.
- `--fallback` — Fail over to another registered provider if the active one is offline.
- `--status` — Print online/offline status for registered providers and exit.
- `--system "..."` — Set a custom system prompt.
- `--max-tokens 1024` — Max output tokens.
- `--temperature 0.7` — Sampling temperature.

### Environment Variables (Alternative to `.local/providers.json`)
You can point any OpenAI-compatible SDK or `cloud-llm-chat` directly at a live tunnel:
- `LLM_BASE_URL` = `https://<tunnel-id>.trycloudflare.com/v1`
- `LLM_API_KEY` = `<session-api-key>`
- `LLM_MODEL` = `qwen3-14b-abliterated`

---

## Troubleshooting

- **`cloud-llm-init --check` fails on Kaggle auth:** Verify `KAGGLE_USERNAME` and `KAGGLE_API_TOKEN` (or `KAGGLE_KEY` / `~/.kaggle/kaggle.json`) in `.env` and re-run `uv run cloud-llm-init`.
- **Kaggle notebook runs but Web UI stays offline:** Check that `KAGGLE_USERNAME` and `KAGGLE_KEY` are toggled **ON** in Kaggle's **Add-ons → Secrets** on your server notebook so it can publish `endpoint.json` to `<username>/cloud-llm-endpoint`.
- **`trycloudflare.com` connection fails briefly after boot:** Cloudflare Quick Tunnel DNS can take 10–30 seconds to propagate; the notebook retries its self-test automatically before staying online.
- **Colab Boot button unavailable:** Google Colab does not offer a headless boot API — start the Colab notebook manually in your browser tab, then click **Sync** or register its endpoint JSON.

---

## License

MIT — see [LICENSE](LICENSE). The optional `colab-mcp/` submodule is licensed under Apache-2.0 (`colab-mcp/LICENSE`).
