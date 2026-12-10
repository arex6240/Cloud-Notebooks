# Cloud-Notebooks

Run a private Qwen3-14B GGUF model on a Kaggle GPU and manage the temporary session from a local chat app. The controller starts the notebook, discovers its Cloudflare tunnel, tracks a local compute budget, reconnects when possible, and records performance metrics. Model weights stay on the cloud runtime.

## First-time setup

You need Python 3.11 or newer, internet access, a Kaggle account with GPU access, and a Kaggle API token or legacy username/key. Kaggle may require account verification or make GPUs unavailable depending on quota and demand.

On Windows, double-click **`Start-Cloud-Notebooks.cmd`**. The launcher creates a Python environment when needed, installs dependencies, and runs the setup prompts. Enter your Kaggle username and token or key when asked. On later launches it opens the app without repeating setup.

For other systems, or if you prefer the command line:

```bash
python -m venv .venv
# Activate .venv, then:
pip install -e .
cloud-llm-launch
```

The launcher opens the app in your browser. The first time you click **Start**, the private Kaggle notebook is created if it does not already exist. Kaggle secrets cannot be enabled by the local app: open the notebook using the link shown in the app and enable **`KAGGLE_USERNAME`** and **`KAGGLE_API_TOKEN`** (or **`KAGGLE_KEY`**) under **Add-ons → Secrets**. If the first run fails before secrets are enabled, return to the app and click **Retry**. Subsequent starts reuse the setup.

The notebook can download the model from Hugging Face on first use. The optional [model uploader](src/resources/kaggle_model_uploader.ipynb) can instead save a private copy in Kaggle. No model weights are downloaded to the local computer.

## Daily use

1. Open the launcher and click **Start**. Startup can take several minutes, especially when the model must be downloaded or a GPU is queued.
2. Send a message once the session says **Ready**. Open **View performance dashboard** for request timings and session history.
3. Click **Stop** when finished. The app reports success only after it can verify the Kaggle notebook has stopped. If the result is unconfirmed, open the notebook from the app, cancel the session in Kaggle, and use **I verified it stopped** after checking it.

The app attempts to rediscover a changed endpoint automatically. The notebook also retries a failed tunnel up to three times. A lost connection does not by itself prove that the GPU has stopped. If recovery cannot finish, the app shows the next action and a link to Kaggle.

## Quota and session limits

The sidebar shows a Kaggle quota snapshot when the authenticated quota service is reachable. Used, reserved, total, reset time, and snapshot age are shown separately. Available time is calculated from Kaggle's reported fields when they are present; unavailable or stale data is identified as such.

The **local seven-day budget** is a separate elapsed-time estimate for sessions tracked by this app. It does not include other Kaggle notebooks, and it may include time when a submitted notebook has not yet received a GPU. An unconfirmed session continues to count until Kaggle confirms it stopped. Actual Kaggle quota can differ.

In **Session settings**, configure the local budget and warning threshold, whether to block new starts or stop at the budget, the idle timeout, and a maximum session duration. The default idle timeout is 15 minutes and the maximum is two hours. An active chat request prevents idle shutdown; the maximum remains a hard safety limit. Remote limits apply on the next start and continue to apply if the local app closes. Kaggle can also terminate or limit sessions independently.

## Performance and privacy

The dashboard shows startup time, request counts and outcomes, response time, time to first content, and output rate when the server supplies token counts. Metrics contain no prompt or response text. Conversations remain in browser local storage; metrics and session history are stored locally in `.local/sessions.sqlite3`.

The local API binds to a loopback address and rejects cross-origin browser requests. The notebook publishes its session key only after checking that an existing endpoint dataset is private; newly created Kaggle datasets are private by default. Kaggle credentials and the endpoint key are stored in local configuration files (`.env` and `.local/providers.json` in a source checkout); keep those files private. They are excluded from Git.

When installed outside a checkout, the app stores its configuration under the user's local application-data directory. Set `CLOUD_NOTEBOOKS_HOME` before launch to choose another location.

## CLI and diagnostics

```bash
cloud-llm-init           # repeat or repair setup
cloud-llm-init --check   # check local configuration and Kaggle connectivity
cloud-llm-chat --status
cloud-llm-chat --prompt "Explain gradient descent"
```

`cloud-llm-chat` connects directly to the registered Kaggle endpoint; request metrics are collected for requests sent through the local web app. The remote model exposes an OpenAI-compatible `/v1` API. The local app exposes its own `/chat` and session-management API.

If the model remains offline, check Kaggle GPU availability and quota, verify the notebook secrets and endpoint dataset privacy, then inspect the notebook logs. Setup accepts both `KAGGLE_API_TOKEN` and the legacy `KAGGLE_USERNAME`/`KAGGLE_KEY` credentials. See [`.env.example`](.env.example) for optional overrides.

## Development

```bash
uv sync
uv run pytest
```

The Kaggle notebooks and metadata template are packaged under [`src/resources`](src/resources), and the local UI lives under [`src/web`](src/web). The project is distributed under the [MIT license](LICENSE).
