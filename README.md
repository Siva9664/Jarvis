# JARVIS

JARVIS is a personal AI agent designed around independent, paired device nodes. Each node can run its own intelligence runtime, memory, policy gate and executor. A central hub is optional, not required for peer-to-peer operation.

## Architecture

```text
Laptop node <--- mutual TLS 1.3 ---> PC node
     |                                  |
Local model, memory, policy       Local model, memory, policy
     |                                  |
Local tools and executor          Local tools and executor
```

Nodes discover peers on a LAN or connect using configured Tailscale addresses. Pairing establishes trust; discovery alone does not authorize actions. The optional legacy hub provides centralized coordination when desired.

| Path | Purpose |
| --- | --- |
| `agent/` | Independent node, desktop launcher and legacy hub agent |
| `mesh/` | Peer discovery, secure links and task delivery |
| `intelligence/` | Local model runtime, memory and learning |
| `planning/` | Request planning and device selection |
| `security/` | Identity, pairing, policy and approvals |
| `model_lab/` | Dataset, training, evaluation and model export |
| `backend/` | Optional FastAPI hub |
| `dashboard/` | React control interface |
| `android/` | Legacy Android skeleton, not a verified native node |
| `shared/` | Shared protocols and constants |
| `tests/` | Automated verification |

See [decentralized architecture](docs/decentralized-architecture.md) and [architecture gaps](docs/architecture-gap-report.md). Physical multi-device networking and native Android operation still require verification.

## Quick start (Linux)

From the repository root, run `bash scripts/start-local.sh` to synchronize Python dependencies, build the dashboard and launch the local desktop. Run `bash scripts/start-local.sh --check` to build and run the automated checks instead. Start Ollama separately and run `jarvis-node setup` once on each device: it offers the model that suits the device, shows the size, downloads it and checks it. JARVIS only uses models that passed this check. For models you installed yourself, run `jarvis-node bench --quick` ([details](docs/models.md)). The launcher reports Ollama availability without exposing the API or changing network permissions.

## Local development

Requirements: Python 3.11+, Node 20+, and [Ollama](https://ollama.com) for anything that talks to a model.

### 1. Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # hub + agent + dev tools
# optional extras:
pip install -e ".[voice]"          # faster-whisper, sounddevice, openWakeWord
pip install -e ".[gui]"            # pyautogui / pynput desktop control
pip install -e ".[browser]"        # Playwright (then: playwright install chromium)
```

### 2. Independent node (recommended)

Start a standalone node with `jarvis-node run`. Use `jarvis-node id` to inspect its identity.
The mesh listener accepts peer connections; pairing and the local policy gate control authorization.
For a local desktop interface, build the dashboard (`cd dashboard && npm ci && npm run build`),
then run `jarvis-desktop` from the installed Python environment.
See the decentralized architecture guide for pairing and network configuration.

### 3. Optional hub (legacy coordination)

The hub **refuses to start** unless `JARVIS_CLUSTER_SECRET` and `JARVIS_JWT_SECRET` are set to at least
32 characters each. Generate them once and keep them out of git:

```bash
export JARVIS_CLUSTER_SECRET="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
export JARVIS_JWT_SECRET="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
export JARVIS_ALLOWED_ORIGINS="http://localhost:3000"   # the dashboard dev server

python -m backend.app.main        # or: jarvis-brain
# or with reload: uvicorn backend.app.main:app --reload   (leave --host at 127.0.0.1)
```

The hub listens on `127.0.0.1:8000` by default (`GET /health` to check). To reach it from other devices, start it with
`JARVIS_HOST=tailscale`. It refuses every other address, such as `0.0.0.0`, unless you add `--unsafe-bind`; it then
logs a warning, because it speaks plain HTTP and takes the cluster secret and the PIN.
API docs: <http://127.0.0.1:8000/docs>.

### 3. Agent

In another shell, with the **same** `JARVIS_CLUSTER_SECRET` exported:

```bash
export JARVIS_BRAIN_URL="http://127.0.0.1:8000"
export JARVIS_BRAIN_WS_URL="ws://127.0.0.1:8000/ws/agent"
python -m agent.run_agent         # or: jarvis-agent
```

### 4. Dashboard

```bash
cd dashboard
npm ci
npm run dev                       # http://localhost:3000
```

The dashboard talks to `http://localhost:8000` unless `VITE_API_BASE` / `VITE_WS_BASE` are set.

### Dev CLI (no hub needed)

```bash
python main.py --help
python main.py --mode chat                                   # chat with tools, asks before risky actions
python main.py --mode fix --path demo_buggy_project --cmd "python3 calculator.py"
python main.py --mode voice                                  # needs the [voice] extra
```

### Tests and lint

```bash
ruff check .
pytest
```

Tests generate random secrets and a temporary data directory themselves (`tests/conftest.py`).
CI (`.github/workflows/ci.yml`) runs ruff and pytest on Python 3.11 and 3.12, a hub start-up check,
and `npm ci && npm run build` for the dashboard.

## Environment variables

On deployed machines these live in `/etc/jarvis/jarvis.env` (mode 600). Never commit real values.

### Hub

| Variable | Required | Default | Purpose |
| --- | --- | --- | --- |
| `JARVIS_CLUSTER_SECRET` | **yes** (≥ 32 chars) | — | Shared secret agents present when they register. |
| `JARVIS_JWT_SECRET` | **yes** (≥ 32 chars) | — | Signs device tokens. |
| `JARVIS_ALLOWED_ORIGINS` | no | *(none)* | Comma-separated browser origins allowed by CORS. `*` is rejected. |
| `JARVIS_HOST` | no | `127.0.0.1` | `127.0.0.1`, `tailscale` (this computer's Tailscale address) or that address itself. Anything else needs `--unsafe-bind`. |
| `JARVIS_PORT` | no | `8000` | Bind port. |
| `JARVIS_OWNER_PIN_HASH` | for PIN approvals | *(none)* | Argon2id hash of the owner PIN, in single quotes. Make it with `python -m security.pin`. |
| `JARVIS_DATA_DIR` | no | `~/.jarvis_central` | SQLite database location. |
| `OLLAMA_BASE_URL` | no | `http://localhost:11434` | Ollama endpoint. |
| `JARVIS_MODEL` | no | `qwen3:4b` | Default chat model. |
| `JARVIS_REASONING_MODEL` | no | `qwen3:8b` | Fallback / reasoning model. |

### Agent

| Variable | Required | Default | Purpose |
| --- | --- | --- | --- |
| `JARVIS_CLUSTER_SECRET` | **yes** | — | Must match the hub's. |
| `JARVIS_BRAIN_URL` | no | `http://localhost:8000` | Hub REST URL. |
| `JARVIS_BRAIN_WS_URL` | no | `ws://localhost:8000/ws/agent` | Hub WebSocket URL. |
| `JARVIS_DEVICE_ID` | no | `<hostname>-<os>` | Stable device identifier. |
| `JARVIS_DEVICE_NAME` | no | `<hostname> (<OS>)` | Display name. |
| `JARVIS_AGENT_WORK_DIR` | no | `~/Projects` | Working directory for project tasks. |

### Dev CLI (`main.py`)

| Variable | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama endpoint. |
| `JARVIS_MODEL` | `qwen3:4b` | Model to use. |
| `JARVIS_DATA_DIR` | `~/.jarvis` | Local memory database location. |
| `JARVIS_SAFETY_MODE` | `standard` | `standard` follows `security/policy.json`; `strict` also asks for SAFE actions. |

### Dashboard (build time)

| Variable | Default | Purpose |
| --- | --- | --- |
| `VITE_API_BASE` | `http://localhost:8000` | Hub REST URL. |
| `VITE_WS_BASE` | `ws://localhost:8000` | Hub WebSocket URL. |
