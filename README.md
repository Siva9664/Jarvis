# JARVIS

JARVIS is one installable app that puts all of your devices — PCs, phone and home devices — under a
single personal AI agent. You talk to it (text now, voice later); it plans the work, runs it on the
right machine, asks your phone for approval when an action is risky, and reports back.

It is built for machines nobody sits at: the hub and agents run in different cities and talk only over
[Tailscale](https://tailscale.com), so everything is designed for drop-outs, power cuts and high latency.

## Architecture

```
            phone / browser (dashboard)
                       │  HTTPS + WebSocket over Tailscale
                       ▼
┌──────────────────────────────────────────┐
│ Hub  ("Central Brain", backend/)          │   one always-on GPU machine
│ FastAPI · SQLite · Ollama · device router │
│ policy + approvals · audit log            │
└──────────────────────────────────────────┘
        ▲ WebSocket (JWT)          ▲
        │                          │
┌───────────────┐          ┌───────────────┐
│ Agent (agent/)│   ...    │ Agent (agent/)│   every other machine
│ shell · files │          │ build · GUI   │
│ coding runner │          │ automation    │
└───────────────┘          └───────────────┘
```

| Path | What it is |
| --- | --- |
| `backend/` | The **hub**: FastAPI app (`backend/app/main.py`). Device registry, task dispatch and routing, approvals, policy engine, memory, Ollama model access, WebSockets for agents and clients. |
| `agent/` | The **device agent** (`agent/run_agent.py`). Registers with the hub, sends heartbeats, runs dispatched tasks (shell, autonomous code fixing, GUI/Wayland and browser automation) and streams output back. |
| `shared/` | Code used by both sides: wire formats (`protocols.py`), enums (`constants.py`) and safety rules (`safety.py`). All wire formats go through here. |
| `dashboard/` | React + Vite + Tailwind web UI: devices, tasks, chat, approvals. Will later be wrapped in Tauri 2 for desktop and Android. |
| `main.py` | Developer CLI: runs the agent loop locally against Ollama (chat, voice or autonomous code repair) without a hub. |
| `android/` | Legacy Compose skeleton, excluded from CI (see `android/README.md`). |
| `docs/prompts/` | Phase build prompts. Phase plans go in `docs/phases/`. |
| `scripts/` | Manual helper scripts (e.g. `smoke_live_ollama.py`, a live check against a real Ollama). |

Every action is classified by risk (SAFE / needs confirmation / BLOCKED) and recorded in the audit log;
risky actions wait for an approval from the dashboard.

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

### 2. Hub (brain)

The hub **refuses to start** unless `JARVIS_CLUSTER_SECRET` and `JARVIS_JWT_SECRET` are set to at least
32 characters each. Generate them once and keep them out of git:

```bash
export JARVIS_CLUSTER_SECRET="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
export JARVIS_JWT_SECRET="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
export JARVIS_ALLOWED_ORIGINS="http://localhost:3000"   # the dashboard dev server

python -m backend.app.main        # or: jarvis-brain
# or with reload: uvicorn backend.app.main:app --reload
```

The hub listens on `127.0.0.1:8000` by default (`GET /health` to check). The OpenAPI docs are off;
set `JARVIS_ENABLE_DOCS=1` for <http://127.0.0.1:8000/docs> on a dev machine.

### 2a. Owner account (dashboard sign-in)

JARVIS has one operator account. Create it once on the hub, in a shell where the hub's environment is
set (same `JARVIS_*` variables, in particular the same `JARVIS_DATA_DIR`):

```bash
python -m backend.app.owner_cli set-password --username owner
# prompts twice for the password (min. 12 characters, not echoed)
python -m backend.app.owner_cli status       # -> Owner account: owner
```

The password is never accepted as a command-line argument. For scripts, pipe it in:
`printf '%s\n' "$PW" | python -m backend.app.owner_cli set-password --username owner --password-stdin`.
Only an scrypt hash is stored (`users` table in the hub DB).

### 3. Agent

In another shell, with the **same** `JARVIS_CLUSTER_SECRET` exported. The agent registers with the
cluster secret and gets a device token, which it sends in the `Authorization` header of `/ws/agent`.
A device token never grants dashboard (operator) access.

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

Open <http://localhost:3000>. You get the sign-in screen; sign in with the owner account. The Vite dev
server proxies `/api`, `/auth`, `/health` and `/ws` to the hub, so the browser sees one origin.
That origin (`http://localhost:3000`) must be in `JARVIS_ALLOWED_ORIGINS`. If the hub is not on
`localhost:8000`, start Vite with `JARVIS_HUB_DEV_URL=http://localhost:8001 npm run dev`.

The session cookie is `Secure`. Chrome and Firefox accept Secure cookies on `http://localhost`. If your
browser does not (Safari), set `JARVIS_COOKIE_SECURE=0` on the hub, **for local development only**.

Sign out with **Sign out** in the top bar. That ends the session on the hub, clears the cookie, closes
the live socket and drops all dashboard data from the page.

## Sign-in and sessions

- **Login:** `POST /auth/login` with `{"username", "password"}` in the JSON body. On success the hub sets
  `jarvis_session`, an opaque random value in an `HttpOnly; SameSite=Strict; Secure` cookie. The hub DB
  stores only its SHA-256. The response returns a CSRF token, which the dashboard keeps in memory only
  (never in `localStorage`, `sessionStorage` or the URL).
- **Session lookup:** `GET /auth/session`. **Logout:** `POST /auth/logout`. Logout invalidates the session
  on the hub, so a copied cookie stops working, and it closes that session's open dashboard sockets.
- **Expiry:** sessions last `JARVIS_SESSION_TTL_HOURS` (default 12). After that every request answers
  401, and the hub closes open dashboard sockets within a few seconds (close code 4401). The dashboard
  then shows the sign-in screen with "Your session ended" and does not try to reconnect.
- **CSRF:** every `POST`/`PUT`/`PATCH`/`DELETE` with the session cookie needs the `X-CSRF-Token` header.
  If the browser sends an `Origin`, it must be in `JARVIS_ALLOWED_ORIGINS`. Login requires an allowed
  `Origin` as well.
- **Brute force:** 5 failed logins per client address in 15 minutes, or 30 in total, answer `429` with
  `Retry-After`. Behind `tailscale serve` every request comes from 127.0.0.1, so in practice this is one
  shared limit of 5. A locked-out owner waits 15 minutes or restarts the hub.
- **WebSockets:** `/ws/client` (dashboard) needs a valid session cookie **and** an allowed `Origin` before
  the handshake completes, so nothing is sent to an anonymous socket. `/ws/agent` needs a device token
  in `Authorization: Bearer …`. Tokens in the URL are refused, because URLs end up in logs.
- **Public routes:** only `GET /health`, `POST /auth/login` and `POST /api/devices/register` (agents,
  cluster secret). Everything else needs the owner session. `tests/test_owner_auth.py` walks all routes
  to enforce this.

### Reset the password or sign out everywhere

On the hub, with its environment loaded:

```bash
python -m backend.app.owner_cli set-password --username owner   # new password; signs out every session
python -m backend.app.owner_cli revoke-sessions                  # keep the password, sign out everywhere
```

If you have lost the password, the same `set-password` command replaces it. Shell access to the hub is
the recovery path.

## Phone access over Tailscale (HTTPS, hub stays private)

The hub keeps listening on `127.0.0.1` only and also serves the built dashboard, so the page and the API
share one origin. `tailscale serve` publishes it **inside your tailnet only**, over HTTPS, with a real
`*.ts.net` certificate. Do **not** use `tailscale funnel`, which would put it on the public internet.

One-time on the Tailscale admin console: enable **MagicDNS** and **HTTPS certificates**
(DNS page → "Enable HTTPS").

On the hub (Ubuntu). Replace `jarvis-hub.tail1234.ts.net` with the name `tailscale status` shows for
this machine.

```bash
cd ~/Jarvis
(cd dashboard && npm ci && npm run build)

export JARVIS_DASHBOARD_DIR="$PWD/dashboard/dist"
export JARVIS_ALLOWED_ORIGINS="https://jarvis-hub.tail1234.ts.net"
# JARVIS_HOST stays 127.0.0.1 (the default); JARVIS_COOKIE_SECURE stays on (default).
python -m backend.app.main

# in another shell: HTTPS on the tailnet -> http://127.0.0.1:8000
sudo tailscale serve --bg 8000
tailscale serve status
```

Agents in other cities use the same HTTPS name:
`JARVIS_BRAIN_URL=https://jarvis-hub.tail1234.ts.net` and
`JARVIS_BRAIN_WS_URL=wss://jarvis-hub.tail1234.ts.net/ws/agent`.

### Sign in from the phone

1. Install Tailscale on the phone, sign in to the same tailnet and switch it on.
2. Open `https://jarvis-hub.tail1234.ts.net` in the phone browser. You get the JARVIS sign-in screen,
   with a valid certificate and no warning.
3. Sign in as `owner`. The overview loads, and the Devices/Tasks pages show "Connected" for the live socket.
4. Tap **Sign out**. You are back at the sign-in screen, and reloading does not bring the data back.
5. Optional: switch Tailscale off on the phone and reload. The page must not load at all, which shows
   the hub is not reachable outside the tailnet.

## Stopping a task (per-task Stop)

Every task card on the **Tasks** page has a **Stop** button while the task is not finished. The labels mean:

| Label | Hub status | Meaning |
| --- | --- | --- |
| Running / Waiting for approval | `EXECUTING` / `WAITING_FOR_APPROVAL` | The task is on its device. |
| **Stopping…** | `CANCELLING` | The stop is saved on the hub and was sent to the task's device. Waiting for the device to confirm. |
| **Stop unconfirmed** | `CANCEL_UNCONFIRMED` | The device could not be reached, lost contact, did not answer within 30 s, or said its runner cannot be interrupted (the detail line says which). Tap **Retry stop**; the hub also re-sends the stop when the device reconnects. |
| **Stopped** | `CANCELLED` | The device confirmed that nothing is executing any more, or the task never reached a device. |

What the agent does:
- **Shell tasks** run in their own process group. Stop sends SIGTERM to the group and to every child it
  knows about, waits up to 5 s, then sends SIGKILL to anything left. It confirms only after checking that
  the shell and all its children have exited; the PIDs are listed in the task's detail line.
- **A task waiting for approval** ends without running. A late approval cannot start it: the hub rejects
  the pending approval and refuses new ones for a stopped task.
- **`run_and_fix_project`** (the autonomous fixer) cannot be interrupted safely. A stop shows
  "Stop unconfirmed" with that explanation, and the task then reports its real result.
- **A task that finished just before the stop** keeps its real result (Completed or Failed). Finished
  tasks never change status.

Only the device assigned to a task can confirm its stop or report its result; messages from any other
device are ignored and recorded in the audit log. The agent records running shell tasks in
`$JARVIS_AGENT_STATE_DIR/running_tasks.json` (default `~/.local/state/jarvis`, mode 600), so a restarted
agent can still find and stop processes it started before.

### Acceptance test from the phone

1. Start the hub and dashboard as in "Phone access over Tailscale", and the agent on the EndeavourOS
   machine with `JARVIS_BRAIN_URL=https://<hub>.ts.net` and `JARVIS_BRAIN_WS_URL=wss://<hub>.ts.net/ws/agent`.
2. On the phone, open `https://<hub>.ts.net/devices` and sign in; the EndeavourOS card shows "online".
3. From any machine on the tailnet (in this repo, with the venv active), list the device IDs, then start
   the harmless task. The script asks for the owner password and approves the task, which runs
   `sleep 60 & sleep 60; wait`:
   ```bash
   python scripts/start_test_task.py --hub https://<hub>.ts.net             # lists device_id values
   python scripts/start_test_task.py --hub https://<hub>.ts.net --device <device_id>
   ```
4. On the phone, open **Tasks**. The new task shows **Running**, and **Devices** shows "Running tasks: 1".
5. Tap **Stop**. It shows **Stopping…**, then **Stopped** once the device confirms. The detail line
   reads "Verified exited: PIDs …".
6. On the EndeavourOS machine, `ps -p <PIDs from step 5>` lists none of them. On the phone, reload:
   the task still shows **Stopped**, and Devices shows "Running tasks: 0".
7. Optional failure check: before tapping Stop, run `kill -STOP <agent PID>` on the EndeavourOS machine.
   The phone shows **Stopping…** and then **Stop unconfirmed** within about 30 s. `kill -CONT <agent PID>`
   brings it to **Stopped**.

`scripts/smoke_task_stop.py` runs the same check locally in a phone-sized headless Chrome
(`--freeze-agent` for step 7).

### Browser smoke test

`scripts/smoke_dashboard_login.py` drives Chrome through sign-in, page restore, the live socket, revoke,
sign-out and the no-reconnect check against a running hub (needs `pip install playwright`). See the
script header for how to run it.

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
| `JARVIS_ALLOWED_ORIGINS` | no | *(none)* | Comma-separated browser origins allowed for CORS, login, CSRF and the dashboard socket. `*` is rejected. Without it, nobody can sign in from a browser. |
| `JARVIS_HOST` | no | `127.0.0.1` | Bind address. Keep loopback and publish with `tailscale serve` (see above). |
| `JARVIS_PORT` | no | `8000` | Bind port. |
| `JARVIS_DATA_DIR` | no | `~/.jarvis_central` | SQLite database location (also holds the owner account and sessions). |
| `JARVIS_SESSION_TTL_HOURS` | no | `12` | Owner session lifetime. |
| `JARVIS_COOKIE_SECURE` | no | `1` | `0` drops the `Secure` cookie flag, for plain-HTTP local dev only. |
| `JARVIS_DASHBOARD_DIR` | no | *(off)* | Serve this built dashboard (`dashboard/dist`) from the hub, on the same origin. |
| `JARVIS_ENABLE_DOCS` | no | *(off)* | `1` enables `/docs` and `/openapi.json`. |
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
| `JARVIS_AGENT_STATE_DIR` | no | `~/.local/state/jarvis` | Where the agent records running task processes, so a restarted agent can still stop them. |

### Dev CLI (`main.py`)

| Variable | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama endpoint. |
| `JARVIS_MODEL` | `qwen3:4b` | Model to use. |
| `JARVIS_DATA_DIR` | `~/.jarvis` | Local memory database location. |
| `JARVIS_SAFETY_MODE` | `standard` | `strict`, `standard` or `permissive`. |

### Dashboard (build time)

| Variable | Default | Purpose |
| --- | --- | --- |
| `VITE_API_BASE` | *(same origin)* | Hub REST URL. Leave unset: the dev proxy and the hub-served build are same-origin. |
| `VITE_WS_BASE` | *(same origin, ws/wss)* | Hub WebSocket URL. Leave unset. |
| `JARVIS_HUB_DEV_URL` | `http://localhost:8000` | Where `npm run dev` proxies API and socket traffic. |
